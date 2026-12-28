#!/bin/bash
#SBATCH --job-name=fastconformer-rnnt
#SBATCH --account=proj_1821
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:28:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=rnnt-2000-b4-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./env.sh
nvidia-smi --query-gpu=name --format=csv
bash "$ROOT/train_rnnt_2000_b4.sh"
