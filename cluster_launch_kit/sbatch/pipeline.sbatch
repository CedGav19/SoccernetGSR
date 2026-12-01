#!/bin/bash
#SBATCH --job-name=KPTS_Scratch
#SBATCH --output=logs/pipeline_%j.out
#SBATCH --error=logs/pipeline__%j.err
#SBATCH --export=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=14:00:00

# Every relative path below (kpts.py, configs/, ./refine_tracklets.sh, ...)
# is resolved against the bundle root, not against sbatch/. Slurm's default
# CWD is wherever `sbatch` was invoked from, so this makes the job robust
# even if that wasn't the bundle root.
cd "$SLURM_SUBMIT_DIR" || exit 1

SECONDS=0
# 1. Charger l'environnement
conda activate SoccernetGSR

python kpts.py

export TORCH_FORCE_WEIGHTS_ONLY_LOAD=0
python inference_soccernetGSR.py --config configs/config.yaml

./refine_tracklets.sh

python write_json_file_team.py

python visualize_prediction_results.py

MINUTES=$((SECONDS / 60))
REMAINING_SECONDS=$((SECONDS % 60))

echo "========================================="
echo "Pipeline terminé avec succès."
echo "Temps total d'exécution : $MINUTES minute(s) et $REMAINING_SECONDS seconde(s)."
echo "========================================="