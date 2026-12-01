#!/bin/bash
#SBATCH --job-name=inference_soccernetGSR
#SBATCH --output=logs/inference_scratch_%j.out
#SBATCH --error=logs/inference_scratch_%j.err
#SBATCH --export=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=14:00:00

# Relative paths below resolve against the bundle root -- see pipeline.sbatch.
cd "$SLURM_SUBMIT_DIR" || exit 1

conda activate SoccernetGSR

export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0

python inference_soccernetGSR.py --config configs/config.yaml
