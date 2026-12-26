#!/bin/bash

#SBATCH --job-name=batchdraw-sample
#SBATCH --clusters=htc
#SBATCH --partition=long
#SBATCH --time=12:00:00
#SBATCH --array=0-6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=/data/stat-opig/kebl8116/bioemu2_fast/logs/%x-%A_%a.out

EXPERIMENT=${1:-exp1}
CACHE=${CACHE:-/data/stat-opig/kebl8116/bioemu2_fast/cache_land}
OUT=${OUT:-runs}
PROTEINS=(trpcage bba villin_hp35 gb1 ubiquitin calmodulin t4_lysozyme)
PROTEIN=${PROTEINS[$SLURM_ARRAY_TASK_ID]}
ENERGY=--energy
if [ "$EXPERIMENT" != exp1 ]; then ENERGY=; fi  # would nearly double its sampling time

source ~/.bashrc
source ~/hpc_env.sh
conda activate /data/stat-opig/kebl8116/envs/conda/bioemu2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD/src

echo "$EXPERIMENT $PROTEIN on $(hostname), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python "experiments/batchdraw/$EXPERIMENT.py" "$CACHE" "$OUT" "$PROTEIN" $ENERGY --sample-only
