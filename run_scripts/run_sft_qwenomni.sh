#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

torchrun --nproc-per-node "${NPROC_PER_NODE:-4}" --nnodes "${NNODES:-1}" \
    --node-rank "${NODE_RANK:-0}" --master-addr "${MASTER_ADDR:-127.0.0.1}" \
    --master-port "${MASTER_PORT:-16666}" src/open_r1/sft.py \
    --model_name_or_path "${BASE_MODEL:-Qwen/Qwen2.5-Omni-7B}" \
    --dataset_name "${DATASET_CONFIG:-data_config/stage1.yaml}" \
    --output_dir "${OUTPUT_DIR:-output/qwen-omni-sft}" \
    --deepspeed "${DEEPSPEED_CONFIG:-run_scripts/zero3_offload.json}" \
    --attn_implementation "${ATTN_IMPLEMENTATION:-sdpa}" \
    --torch_dtype bfloat16 --bf16 true \
    --freeze_vision_modules true --use_audio_in_video true \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
    --gradient_checkpointing true --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --num_train_epochs "${NUM_TRAIN_EPOCHS:-3}" --learning_rate 1e-5 \
    --data_seed "${DATA_SEED:-42}" --seed "${SEED:-42}" \
    --dataloader_num_workers 0 --report_to none --save_steps 100
