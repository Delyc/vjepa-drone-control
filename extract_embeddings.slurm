#!/bin/bash

#SBATCH --job-name=aerogest-embeddings
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/embeddings_%j.out
#SBATCH --error=logs/embeddings_%j.err

set -e

cd ~/scratch/AeroGest

module load python/3.11.11-5e66
source .venv/bin/activate

export PYTHONPATH="$PWD/vjepa2:$PWD:$PYTHONPATH"

python -u analysis/extract_embeddings.py
