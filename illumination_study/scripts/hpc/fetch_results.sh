#!/bin/bash
# Pull the metrics, logs and renders back from CX3. Heavy per-frame renders are
# fetched only for the scenes named on the command line, since the full set is
# tens of gigabytes.
#
#   bash hpc/fetch_results.sh                 # metrics, logs, depth metrics
#   bash hpc/fetch_results.sh colon_near_wall_Am   # ... plus that scene's renders
set -euo pipefail

HPC_USER=yl15425
HPC_HOST=login.cx3.hpc.imperial.ac.uk
SOCK="${HOME}/.ssh/hpc.sock"
LOCAL="${HOME}/Documents/my_repo/endo_dac-endog_slam-vrcaps"
EPHEMERAL=/rds/general/user/${HPC_USER}/ephemeral
EL_RUNS="${EPHEMERAL}/endolight/runs"
EL_DATA="${EPHEMERAL}/endolight/data/vrcaps"
EL_HOME="/rds/general/user/${HPC_USER}/home/endolight"

DEST="${LOCAL}/work/runs_hpc"
mkdir -p "$DEST" "${LOCAL}/work/logs_hpc"

pull() { rsync -a -e "ssh -S ${SOCK}" "$@"; }

echo "== metrics =="
pull --include='*/' --include='recon_metrics.json' --include='heldout_metrics.json' \
     --include='runtimes.txt' --include='config.py' --exclude='*' \
     "${HPC_USER}@${HPC_HOST}:${EL_RUNS}/" "$DEST/"

echo "== depth metrics =="
pull --include='*/' --include='depth_metrics.json' --include='stats.json' \
     --include='depth_metrics_summary.json' --exclude='*' \
     "${HPC_USER}@${HPC_HOST}:${EL_DATA}/" "${LOCAL}/work/data_hpc/"

echo "== logs =="
pull "${HPC_USER}@${HPC_HOST}:${EL_HOME}/logs/" "${LOCAL}/work/logs_hpc/"

for SCENE in "$@"; do
  echo "== renders for ${SCENE} =="
  for GROUP in VRCaps_gt_gtpose VRCaps_pred_gtpose VRCaps_gt_track VRCaps_pred_track; do
    pull --ignore-missing-args \
      "${HPC_USER}@${HPC_HOST}:${EL_RUNS}/${GROUP}/${SCENE}/" \
      "$DEST/${GROUP}/${SCENE}/" || true
  done
done

echo "== what came back =="
find "$DEST" -name recon_metrics.json | wc -l | xargs echo "recon_metrics.json files:"
