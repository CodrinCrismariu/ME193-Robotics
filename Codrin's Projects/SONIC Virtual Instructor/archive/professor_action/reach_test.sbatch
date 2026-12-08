#!/bin/bash
#SBATCH --job-name=prof-spatial-test
#SBATCH --partition=batch
#SBATCH --nice=10000
#SBATCH --cpus-per-task=3
#SBATCH --mem=5G
#SBATCH --time=00:25:00
#SBATCH --output=logs/spatial-test-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=kinematics-env/bin/python
bundle=${MOTION_BUNDLE:-checkpoints/tracking-study}
language=${CUE_BUNDLE:-checkpoints/reach-word-cues-strict}
decoder=${LANGUAGE_ROWS:-reports/learned-language.json}
out=${RESULTS_DIR:-reports/selected-offline}
mkdir -p "$out"
$py -u -m professor_action.spatial_playback --language "$language" \
    --clocks runs/professor-action/final-validation/reach-speech-clocks.json --out "$out/playback.json"
$py -u -m professor_action.reach_benchmark evaluate --inputs reports/paired-input.npz --language "$decoder" \
    --bundle "$bundle" --out "$out/command"
$py -u -m professor_action.reach_benchmark evaluate --inputs reports/paired-input.npz --language "$out/playback.json" \
    --bundle "$bundle" --triggers "$out/playback.json" --out "$out/spoken"
$py -u -m professor_action.reach_transfer evaluate --language "$decoder" --bundle "$bundle" \
    --audit reports/novel-source-audit.json --out "$out/transfer"
