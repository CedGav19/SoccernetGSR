#!/bin/bash
#SBATCH --job-name=visualize
#SBATCH --output=logs/visualize%j.out
#SBATCH --error=logs/visualize%j.err
#SBATCH --export=ALL
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=14:00:00  # 15h pour être sûr de couvrir les 50min de vidéo

# Relative paths below resolve against the bundle root -- see pipeline.sbatch.
cd "$SLURM_SUBMIT_DIR" || exit 1

# 1. Charger l'environnement
conda activate SoccernetGSR

# 2. Lancer le script Python
# Assure-toi d'être dans le dossier où se trouve run_kpts_scratch.py et kpts.py
python visualize_prediction_results.py