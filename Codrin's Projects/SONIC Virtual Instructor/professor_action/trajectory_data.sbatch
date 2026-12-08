#!/bin/bash
#SBATCH --job-name=prof-trajectory-data
#SBATCH --partition=batch
#SBATCH --nice=10000
#SBATCH --cpus-per-task=10
#SBATCH --mem=18G
#SBATCH --time=00:35:00
#SBATCH --output=logs/trajectory-data-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
corpus_dir=$(mktemp -d "${SLURM_TMPDIR:-./data}/trajectory-v1-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$corpus_dir"' EXIT
archive=../../../local-storage-20261130/archives/training-corpora.tar.zst
tar --zstd -xf "$archive" --warning=no-unknown-keyword -C "$corpus_dir" assets/beat2/manifest.json assets/beat2/pose assets/beat2/audio
kinematics-env/bin/python -u -m professor_action.trajectory_data \
  --source ../../data/professor-action --beat "$corpus_dir/assets/beat2" \
  --speech-wavs ../../data/professor-action/teacher --out data/trajectory-v1 \
  --workers 9 --max-beat-train 72 --max-kimodo-train 112
kinematics-env/bin/python -u -m professor_action.trajectory_data --out data/trajectory-v1 --oracle-per-source 2
