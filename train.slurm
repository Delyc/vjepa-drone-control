#!/bin/bash

#SBATCH --job-name=aerogest-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -e

cd ~/scratch/AeroGest

module load python/3.11.11-5e66
source .venv/bin/activate

export PYTHONPATH="$PWD/vjepa2:$PWD:$PYTHONPATH"

nvidia-smi

python -u train.py
