#!/bin/bash
set -e

PYTHON_EXEC="/home/cgavage/anaconda3/envs/SoccernetGSR/bin/python" # replace conda env


echo "Creating court files..."
$PYTHON_EXEC IDATR/create_court_file.py

echo "All scripts executed successfully."
