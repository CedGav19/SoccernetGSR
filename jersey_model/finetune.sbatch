#!/bin/bash
#SBATCH --job-name=inference_soccernetGSR
#SBATCH --output=logs/fineTune%j.out
#SBATCH --error=logs/fineTune%j.err
#SBATCH --export=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=14:00:00  


conda activate SoccernetGSR

python jersey_model/fineTune.py 
