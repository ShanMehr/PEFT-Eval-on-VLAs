#!/bin/bash
#SBATCH --job-name=train_qlora
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --account=publicgrp          # Replace with your PI/class group (e.g., <pi_id>grp) if you have one
#SBATCH --partition=low              # Use 'low' for free/public GPUs, or 'high' if your group owns GPU time
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1                 # Or specify type: gpu:a100:1 or gpu:a6000:1
#SBATCH --time=08:00:00

set -e
mkdir -p logs

# Ensure pixi is on PATH on compute nodes
export PATH="$HOME/.pixi/bin:$PATH"

# Keep Hugging Face / Torch caches off your 20 GB home directory
export HF_HOME="/nfs/hive/scratch/$USER/hf_cache"
export TORCH_HOME="/nfs/hive/scratch/$USER/torch_cache"
mkdir -p "$HF_HOME" "$TORCH_HOME"

echo "Job ID: $SLURM_JOB_ID | Node: $(hostname) | GPU: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Run the Pixi task using the cuda environment
pixi run --frozen -e cuda train_qlora
