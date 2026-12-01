#!/bin/bash
#SBATCH --job-name=refine
#SBATCH --output=logs/refine%j.out
#SBATCH --error=logs/refine%j.err
#SBATCH --export=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=8:00:00

# Relative paths below resolve against the bundle root -- see pipeline.sbatch.
cd "$SLURM_SUBMIT_DIR" || exit 1

# 1. Charger l'environnement
conda activate SoccernetGSR


./refine_tracklets.sh
