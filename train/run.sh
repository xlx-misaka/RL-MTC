#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-smoke}
MODEL=${MODEL:-"$PWD/models/Qwen3-VL-8B-Instruct"}
DATA=${DATA:-"$PWD/data/vtool"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export NPROC_PER_NODE=1 IMAGE_MAX_TOKEN_NUM=${IMAGE_MAX_TOKEN_NUM:-1152}
export TOKENIZERS_PARALLELISM=false
NUM_GEN=${NUM_GEN:-8}
GRAD_ACCUM=${GRAD_ACCUM:-32}
GEN_BATCH=${GEN_BATCH:-$NUM_GEN}
MAX_COMPLETION_LEN=${MAX_COMPLETION_LEN:-512}
REPORT_TO=${REPORT_TO:-tensorboard}
case "$MODE" in
  smoke) split=smoke_32; limit=4; save=4;;
  pilot) split=pilot_5000; limit=50; save=25;;
  full)  split=pilot_5000; limit=625; save=50;;
  *) echo "usage: bash train/run.sh smoke|pilot|full"; exit 2;;
esac
limit=${MAX_STEPS:-$limit}
# The 50-step pilot is a timing test. For a final run start clean, preserving the LR schedule.
python - "$MODEL" "$NUM_GEN" "$GRAD_ACCUM" "$GEN_BATCH" <<'PYGPU'
import json, sys
from pathlib import Path
import torch

model = Path(sys.argv[1])
num_gen, grad_accum, gen_batch = map(int, sys.argv[2:5])
for shard in set(json.loads((model / 'model.safetensors.index.json').read_bytes())['weight_map'].values()):
    if not (model / shard).is_file():
        sys.exit(f'Missing shard: {shard}. Run python train/model.py first.')
if num_gen < 2:
    sys.exit(f'NUM_GEN must be >= 2, got {num_gen}.')
if grad_accum % num_gen != 0:
    sys.exit(f'GRAD_ACCUM ({grad_accum}) must be divisible by NUM_GEN ({num_gen}).')
if gen_batch % num_gen != 0:
    sys.exit(f'GEN_BATCH ({gen_batch}) must be divisible by NUM_GEN ({num_gen}).')
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    sys.exit(
        'An Ampere+ (SM 8.0+) CUDA GPU with hardware BF16 support is required; '
        'Turing GPUs (e.g. RTX 2080 Ti) are not supported. '
        'For CPU testing use python -m tests.cpu_step.'
    )
print(torch.cuda.get_device_name(0))
PYGPU
python train/vtool.py "$DATA" "$split" "outputs/prepared/$split.jsonl"
args=()
if [[ -n "${RESUME:-}" ]]; then args+=(--resume_from_checkpoint "$RESUME"); fi
swift rlhf --rlhf_type grpo --loss_type grpo --model "$MODEL" --dataset "$PWD/outputs/prepared/$split.jsonl" \
  --system "" \
  --external_plugins "$PWD/train/refocus_plugin.py" \
  --reward_funcs refocus_match --multi_turn_scheduler refocus_one_edit --max_turns 2 \
  --remove_unused_columns false --split_dataset_ratio 0 --loss_scale default \
  --tuner_type lora --lora_rank 32 --lora_alpha 64 --lora_dropout 0 \
  --target_modules all-linear --freeze_vit true --freeze_aligner true \
  --torch_dtype bfloat16 --bf16 true --gradient_checkpointing true \
  --learning_rate 5e-6 --warmup_ratio 0.03 --beta 0.01 --max_grad_norm 1 \
  --max_length 4096 --max_completion_length "$MAX_COMPLETION_LEN" --completion_length_limit_scope per_round \
  --temperature 1.0 --top_p 0.95 --num_generations "$NUM_GEN" --per_device_train_batch_size 1 \
  --gradient_accumulation_steps "$GRAD_ACCUM" --generation_batch_size "$GEN_BATCH" \
  --max_steps "$limit" --seed 42 --data_seed 42 \
  --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization "${VLLM_MEM:-0.40}" \
  --vllm_max_model_len 4096 --vllm_max_num_seqs "${SEQS:-4}" \
  --vllm_limit_mm_per_prompt '{"image":2,"video":0}' \
  --output_dir "$PWD/outputs/$MODE" --logging_steps 1 --log_completions true --save_steps "$save" \
  --save_total_limit 4 --save_only_model false --report_to "$REPORT_TO" "${args[@]}"
