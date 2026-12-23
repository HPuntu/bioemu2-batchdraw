#!/bin/bash
# Score all proteins together once sampling has finished. No GPU needed. Submit from the
# repository root:
#   sbatch --dependency=afterok:<sample job id> experiments/batchdraw/score.sbatch exp1
#SBATCH --job-name=batchdraw-score
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
EXPERIMENT=${1:-exp1}
CACHE=${CACHE:-/data/stat-opig/kebl8116/bioemu2_fast/cache_land}
OUT=${OUT:-runs}

source ~/.bashrc
conda activate /data/stat-opig/kebl8116/envs/conda/bioemu2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD/src

python "experiments/batchdraw/$EXPERIMENT.py" "$CACHE" "$OUT"
