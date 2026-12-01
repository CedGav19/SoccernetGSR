#!/bin/bash
#SBATCH --job-name=createcourt
#SBATCH --output=logs/createcourt%j.out
#SBATCH --error=logs/createcourt%j.err
#SBATCH --export=ALL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=14:00:00  

conda activate SoccernetGSR
./create_court.sh