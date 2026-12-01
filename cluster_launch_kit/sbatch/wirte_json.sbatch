#!/bin/bash
#SBATCH --job-name=writejson
#SBATCH --output=logs/writejson%j.out
#SBATCH --error=logs/writejson%j.err
#SBATCH --export=ALL
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=14:00:00

# Relative paths below resolve against the bundle root -- see pipeline.sbatch.
cd "$SLURM_SUBMIT_DIR" || exit 1

# 1. Charger l'environnement
conda activate SoccernetGSR

# 2. Lancer le script Python
# Assure-toi d'être dans le dossier où se trouve run_kpts_scratch.py et kpts.py
python write_json_file_team.py