#!/bin/bash
set -e

# Relies on the caller (pipeline.sbatch / refin_tracklets.sbatch) having
# already run `conda activate SoccernetGSR` -- no hardcoded interpreter path,
# so this works regardless of which user/machine the conda env lives on.
PYTHON_EXEC="python"

echo "Removing double bboxes..."
$PYTHON_EXEC IDATR/rmv_doub_bbox.py

echo "Generating tracklets..."
$PYTHON_EXEC IDATR/gen_tracklets.py

echo "Refining tracklets..."
$PYTHON_EXEC IDATR/refine_tracklets.py

echo "Creating court files..."
$PYTHON_EXEC IDATR/create_court_file.py

echo "All scripts executed successfully."
