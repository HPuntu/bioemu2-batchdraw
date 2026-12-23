#!/bin/bash

#SBATCH --job-name=batchdraw-score
#SBATCH --clusters=htc
#SBATCH --partition=long
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --output=/data/stat-opig/kebl8116/bioemu2_fast/logs/%x-%A_%a.out

EXPERIMENT=${1:-exp1}
CACHE=${CACHE:-/data/stat-opig/kebl8116/bioemu2_fast/cache_land}
OUT=${OUT:-runs}

source ~/.bashrc
source ~/hpc_env.sh
conda activate /data/stat-opig/kebl8116/envs/conda/bioemu2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD/src

python "experiments/batchdraw/$EXPERIMENT.py" "$CACHE" "$OUT"
