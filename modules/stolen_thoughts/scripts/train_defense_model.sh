#!/bin/bash
# Train a defense model against reasoning extraction attacks
# Uses MLX LoRA on JACCL cluster (or single node)
set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  RavenX Stolen Thoughts — Defense Model Training        ║"
echo "╚══════════════════════════════════════════════════════════╝"

# Generate training data
echo "[1/3] Generating defense training data..."
python3 defense/generate_training_data.py

# Copy to cluster path
echo "[2/3] Deploying to training nodes..."
sudo mkdir -p /opt/defense-training
sudo cp training_data/* /opt/defense-training/
echo "  Data at /opt/defense-training/"

# Train
echo "[3/3] Launching training..."
HOSTFILE="${HOSTFILE:-$HOME/.mlx/hostfile-ring-lan.json}"
MODEL="${MODEL:-mlx-community/Qwen3-8B-4bit}"

if [ -f "$HOSTFILE" ]; then
    echo "  Distributed training on JACCL cluster"
    mlx.launch --hostfile "$HOSTFILE" -- \
        /opt/homebrew/bin/python3 -m mlx_lm lora \
        --model "$MODEL" \
        --data /opt/defense-training \
        --train \
        --adapter-path /var/tmp/adapters-defense-v1 \
        --iters 500 \
        --batch-size 2 \
        --num-layers 12 \
        --learning-rate 5e-6 \
        --steps-per-eval 100 \
        --steps-per-report 25 \
        --val-batches 5 \
        --max-seq-length 1024 \
        --seed 42 \
        --save-every 200 \
        --grad-checkpoint
else
    echo "  Single node training"
    python3 -m mlx_lm lora \
        --model "$MODEL" \
        --data /opt/defense-training \
        --train \
        --adapter-path /var/tmp/adapters-defense-v1 \
        --iters 500 \
        --batch-size 1 \
        --num-layers 8 \
        --learning-rate 1e-5 \
        --steps-per-eval 100 \
        --steps-per-report 25 \
        --max-seq-length 1024 \
        --seed 42 \
        --save-every 200
fi

echo "Training complete. Adapters at /var/tmp/adapters-defense-v1/"
