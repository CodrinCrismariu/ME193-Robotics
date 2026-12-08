#!/bin/bash
#SBATCH --job-name=prof-students
#SBATCH --partition=gpu
#SBATCH --dependency=singleton
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=logs/binding-language-%j.log
set -euo pipefail
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
cd "$SLURM_SUBMIT_DIR"
../../piper-env/bin/python -u -m professor_action.binding_training \
    --holdout professor_action/binding_holdout.json --previous data/contact-language/heldout.json \
    --baseline checkpoints/contact-language --out checkpoints/contact-bind-v2 --report reports/binding-language.json
