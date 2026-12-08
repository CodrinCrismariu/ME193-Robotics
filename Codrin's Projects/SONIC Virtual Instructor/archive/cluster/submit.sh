#!/bin/bash
set -euo pipefail
# Prefer a different node from other running work under this user's account.
other_nodes=$(squeue --me --states=RUNNING --noheader -o '%j %N' | awk '$1 != "g1-instructor" {print $2}' | sort -u | paste -sd, -)
options=(--nice=10000)
if [[ -n "$other_nodes" ]]; then
  options+=(--exclude="$other_nodes")
fi
sbatch "${options[@]}" cluster/train.sbatch "$@"
