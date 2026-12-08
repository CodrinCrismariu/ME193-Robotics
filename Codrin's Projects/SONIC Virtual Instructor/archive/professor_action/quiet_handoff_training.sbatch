#!/bin/bash
#SBATCH --job-name=prof-handoff-fit
#SBATCH --partition=batch
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:10:00
#SBATCH --output=logs/prof-handoff-fit-%j.log
set -euo pipefail
umask 077
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/kinematics-env/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
../../piper-env/bin/python -u -m professor_action.quiet_handoff_training --out checkpoints/listening-stop-v3 --reference checkpoints/listening-stop-v2
