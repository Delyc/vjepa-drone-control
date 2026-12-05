#!/bin/bash

#SBATCH --job-name=temporal-ablation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/temporal_%j.out
#SBATCH --error=logs/temporal_%j.err

set -e

cd ~/scratch/AeroGest

module load python/3.11.11-5e66
source .venv/bin/activate

export PYTHONPATH="$PWD/vjepa2:$PWD:$PYTHONPATH"

python -u analysis/temporal_ablation.py
