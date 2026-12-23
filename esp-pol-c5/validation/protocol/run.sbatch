#!/bin/bash
#SBATCH --job-name=c5-A80-paired
#SBATCH --account=ccm
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --gpus=h100_pcie:1
#SBATCH --time=01:20:00
#SBATCH --no-requeue
#SBATCH --output=run-%j.out
set -eo pipefail
umask 077
run="$PWD"
test "${SLURM_RESTART_COUNT:-0}" = 0
cd ../..
source esp_pol_c5/env_amoeba.sh
source esp_pol_c5/_scratch.sh
source esp_pol_c5/_deadline.sh
seconds=$((ESP_POL_JOB_END - $(date +%s)))
test "$seconds" -le 4800
test "$seconds" -gt 240
timeout -k 15 "$((seconds-120))" python -B -u "$run/same80.py" --run
