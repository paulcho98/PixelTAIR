#!/bin/bash
# GPU checks of the round-18 change (W&B, validation, prompt devices per process). Arguments: tree, cards, runs...
# Every run writes smoke_r18/<name> and logs/smoke_r18_<name>{,_memory}.log.
R=/work/pixeltair_runs
PY=/envs/scalesr/bin/python
export PATH=$(dirname $PY):$PATH PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
export WANDB_MODE=offline WANDB_ENTITY=wandb-entity WANDB_PROJECT=PixelTAIR NETRC=/dev/null; unset WANDB_API_KEY
cd $R/$1 || exit 1; export CUDA_VISIBLE_DEVICES=$2; shift 2
mkdir -p $R/smoke_r18
measured() {  # name, command
  local name=$1; shift
  ( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $CUDA_VISIBLE_DEVICES | tr '\n' ' ')"; sleep 1; done ) > $R/logs/smoke_r18_${name}_memory.log &
  local sampler=$!
  "$@" > $R/logs/smoke_r18_$name.log 2>&1
  echo "SMOKE_R18_EXIT $?" >> $R/logs/smoke_r18_$name.log
  kill $sampler
}
smoke() {  # name, config file, prompt devices: the smoke with two processes
  measured $1 $PY -m torch.distributed.run --standalone --nproc_per_node 2 tests/pixeltair/gpu_training.py \
    --cell $2 --output $R/smoke_r18/$1 --prompt-device "$3" data.batch_size=1
}
launch() {  # name, config file, processes, accumulation, steps, settings: the trainer as the owner starts it
  local name=$1 config=$2 processes=$3 accumulation=$4 steps=$5; shift 5
  local several=""; [ $processes -gt 1 ] && several="--multi_gpu"
  measured $name accelerate launch $several --num_machines 1 --num_processes $processes --mixed_precision bf16 --dynamo_backend no \
    --main_process_port 29617 train.py --config configs/pixeltair/$config.yaml data.batch_size=1 \
    train.gradient_accumulation_steps=$accumulation train.max_steps=$steps train.save_every=1000 paths.output_dir=$R/smoke_r18/$name "$@"
}
for run in "$@"; do
  case $run in
    bind_2p_smoke) smoke $run a1l1 "[cuda:2,cuda:3]" ;;
    sentence_2p_smoke) smoke $run asl0 "[cuda:2,cuda:3]" ;;
    bind_1p_smoke) measured $run $PY tests/pixeltair/gpu_training.py --cell a1l1 --output $R/smoke_r18/$run --prompt-device cuda:1 data.batch_size=1 ;;
    sentence_1p_smoke) measured $run $PY tests/pixeltair/gpu_training.py --cell asl0 --output $R/smoke_r18/$run --prompt-device cuda:1 data.batch_size=1 ;;
    bind_2p_speed) launch $run a1l1 2 8 10 "text.prompt_device=[cuda:2,cuda:3]" logging.wandb=true ;;
    sentence_2p_speed) launch $run asl0 2 8 10 "text.prompt_device=[cuda:2,cuda:3]" logging.wandb=true ;;
    bind_2p_reports) launch $run a1l1 2 8 4 "text.prompt_device=[cuda:2,cuda:3]" logging.wandb=true logging.name=bind_ocr_loss validation.every=2 ;;
    bind_1p_reports) launch $run a1l1 1 16 4 text.prompt_device=cuda:1 logging.wandb=true logging.name=bind_ocr_loss validation.every=2 ;;
    no_text_2p_reports) launch $run a0l0 2 8 4 logging.wandb=true logging.name=no_text validation.every=2 ;;
    bind_2p_shared) launch $run a1l1 2 8 5 "text.prompt_device=[cuda:2,cuda:2]" logging.wandb=true ;;
    bind_2p_speed_resumed) launch bind_2p_speed a1l1 2 8 12 "text.prompt_device=[cuda:2,cuda:2]" logging.wandb=true validation.every=12 validation.images=16 --resume ;;
    bind_4p_speed) launch $run a1l1 4 4 10 "text.prompt_device=[cuda:4,cuda:5,cuda:6,cuda:7]" logging.wandb=true ;;
  esac
done
