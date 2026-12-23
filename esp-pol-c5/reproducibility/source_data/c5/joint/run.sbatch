#!/bin/bash
#SBATCH --job-name=c5-joint4
#SBATCH --partition=gpu
#SBATCH --account=ccm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --gpus=h100_pcie:1
#SBATCH --time=02:34:00
#SBATCH --no-requeue
#SBATCH --output=gpu-%j.out
set -eo pipefail
umask 077
run="$PWD"
test "${SLURM_RESTART_COUNT:-0}" = 0
cd ../..
source esp_pol_c5/env_amoeba.sh
source esp_pol_c5/_scratch.sh
source esp_pol_c5/_deadline.sh
test "$ESP_POL_JOB_END" -gt "$(date +%s)"
test "$((ESP_POL_JOB_END-$(date +%s)))" -le 9292
mkdir "$run/job-$SLURM_JOB_ID"
nvidia-smi --query-gpu=gpu_name,uuid,driver_version --format=csv > "$run/job-$SLURM_JOB_ID/gpu.csv"
python -B -u "$run/joint.py" old
source "$run/new.sh"
python -B -u "$run/joint.py" go
