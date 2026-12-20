#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-smoke}
MODEL=${MODEL:-"$PWD/models/Qwen3-VL-8B-Instruct"}
DATA=${DATA:-"$PWD/data/vtool"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export NPROC_PER_NODE=1 IMAGE_MAX_TOKEN_NUM=${IMAGE_MAX_TOKEN_NUM:-1152}
export TOKENIZERS_PARALLELISM=false
case "$MODE" in
  smoke) split=smoke_32; limit=4; save=4;;
  pilot) split=pilot_5000; limit=50; save=25;;
  full)  split=pilot_5000; limit=625; save=50;;
  *) echo "usage: bash train/run.sh smoke|pilot|full"; exit 2;;
esac
# The 50-step pilot is a timing test. For a final run start clean, preserving the LR schedule.
python - "$MODEL" <<'PYGPU'
import json,sys
from pathlib import Path
import torch
model=Path(sys.argv[1])
for shard in set(json.loads((model/'model.safetensors.index.json').read_bytes())['weight_map'].values()):
    if not (model/shard).is_file():
        sys.exit(f'Missing shard: {shard}. Run python train/model.py first.')
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    sys.exit('A CUDA GPU with BF16 support is required. For CPU testing use python -m tests.cpu_step.')
print(torch.cuda.get_device_name(0))
PYGPU
python train/vtool.py "$DATA" "$split" "outputs/prepared/$split.jsonl"
args=()
if [[ -n "${RESUME:-}" ]]; then args+=(--resume_from_checkpoint "$RESUME"); fi
swift rlhf --rlhf_type grpo --loss_type grpo --model "$MODEL" --dataset "$PWD/outputs/prepared/$split.jsonl" \
  --external_plugins "$PWD/train/refocus_plugin.py" \
  --reward_funcs refocus_match --multi_turn_scheduler refocus_one_edit --max_turns 2 \
  --remove_unused_columns false --split_dataset_ratio 0 --loss_scale default \
  --tuner_type lora --lora_rank 32 --lora_alpha 64 --lora_dropout 0 \
  --target_modules all-linear --freeze_vit true --freeze_aligner true \
  --torch_dtype bfloat16 --bf16 true --gradient_checkpointing true \
  --learning_rate 5e-6 --warmup_ratio 0.03 --beta 0.01 --max_grad_norm 1 \
  --max_length 4096 --max_completion_length 256 --completion_length_limit_scope per_round \
  --temperature 1.0 --top_p 0.95 --num_generations 4 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 32 --generation_batch_size "${GEN_BATCH:-8}" \
  --max_steps "$limit" --seed 42 --data_seed 42 \
  --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization "${VLLM_MEM:-0.40}" \
  --vllm_max_model_len 4096 --vllm_max_num_seqs "${SEQS:-4}" \
  --vllm_limit_mm_per_prompt '{"image":2,"video":0}' \
  --output_dir "$PWD/outputs/$MODE" --logging_steps 1 --log_completions true --save_steps "$save" \
  --save_total_limit 4 --save_only_model false --report_to none "${args[@]}"
