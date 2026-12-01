#!/bin/bash
set -e

# Relies on the caller (create_court.sbatch) having already run
# `conda activate SoccernetGSR` -- no hardcoded interpreter path.
PYTHON_EXEC="python"


echo "Creating court files..."
$PYTHON_EXEC IDATR/create_court_file.py

echo "All scripts executed successfully."
