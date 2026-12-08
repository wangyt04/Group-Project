#!/bin/bash
# Chain the whole study on CX3. Run on the login node:
#   bash ~/endolight/code/hpc/submit_all.sh [env_job_id]
# Passing the id of an already-submitted env build makes the rest wait on it.
set -euo pipefail
export PATH=/opt/pbs/bin:$PATH
cd "$HOME/endolight/code/hpc"

ENVJOB="${1:-}"
if [ -z "$ENVJOB" ]; then
  ENVJOB=$(qsub env_build.pbs)
  echo "env_build      $ENVJOB"
fi

DEPTH=$(qsub -W depend=afterok:"$ENVJOB" infer_depth.pbs)
echo "infer_depth    $DEPTH   (after $ENVJOB)"

# The exposure-matched arm answers the research question, so it goes first.
MATCHED=$(qsub -W depend=afterok:"$DEPTH" -v ARM=matched -N endolight_recon_m recon_array.pbs)
echo "recon matched  $MATCHED   (after $DEPTH)"

DELIVERED=$(qsub -W depend=afterok:"$DEPTH" -v ARM=delivered -N endolight_recon_d recon_array.pbs)
echo "recon delivered $DELIVERED  (after $DEPTH)"

qstat -u "$USER"
