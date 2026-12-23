#!/bin/bash
# Sample every protein, one GPU and one array task each. Submit from the repository root:
#   sbatch experiments/batchdraw/sample.sbatch exp1
# Finished batches are skipped, so resubmit the same command after a failure or timeout.
#SBATCH --job-name=batchdraw-sample
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --time=12:00:00
#SBATCH --array=0-6
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_sku:A100|gpu_sku:RTX8000"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%A_%a.out
EXPERIMENT=${1:-exp1}
CACHE=${CACHE:-/data/stat-opig/kebl8116/bioemu2_fast/cache_land}
OUT=${OUT:-runs}
PROTEINS=(trpcage bba villin_hp35 gb1 ubiquitin calmodulin t4_lysozyme)
PROTEIN=${PROTEINS[$SLURM_ARRAY_TASK_ID]}

source ~/.bashrc
conda activate /data/stat-opig/kebl8116/envs/conda/bioemu2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD/src

echo "$EXPERIMENT $PROTEIN on $(hostname), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python "experiments/batchdraw/$EXPERIMENT.py" "$CACHE" "$OUT" "$PROTEIN" --energy --sample-only
