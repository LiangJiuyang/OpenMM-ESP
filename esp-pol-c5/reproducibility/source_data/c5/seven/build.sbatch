#!/bin/bash
#SBATCH --account=ccm
#SBATCH --partition=ccm
#SBATCH --job-name=c5-rc7-build
#SBATCH --cpus-per-task=2
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=cpu-%j.out
set -eo pipefail
umask 077
run="$PWD"
cd ../..
source amoeba_buffered147_esp/native_env.sh
module switch cuda/12.5.1 cuda/12.8.0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -u "$run/build_rc.py"
