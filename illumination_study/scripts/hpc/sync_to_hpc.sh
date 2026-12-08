#!/bin/bash
# Push code, weights and the converted scenes to CX3 over the shared ssh socket.
set -euo pipefail

HPC_USER=yl15425
HPC_HOST=login.cx3.hpc.imperial.ac.uk
SOCK="${HOME}/.ssh/hpc.sock"
LOCAL="${HOME}/Documents/my_repo/endo_dac-endog_slam-vrcaps"
HOME_REMOTE=/rds/general/user/${HPC_USER}/home
EPHEMERAL=/rds/general/user/${HPC_USER}/ephemeral
EL_HOME="${HOME_REMOTE}/endolight"
EL_DATA="${EPHEMERAL}/endolight/data/vrcaps"

remote() { ssh -S "${SOCK}" "${HPC_USER}@${HPC_HOST}" "$@"; }
push() { rsync -a --info=progress2 -e "ssh -S ${SOCK}" "$@"; }

remote "mkdir -p ${EL_HOME}/code ${EL_HOME}/weights ${EL_HOME}/logs ${EL_DATA} ${EPHEMERAL}/endolight/runs"

echo "== code =="
# pretrained_model/ is a local copy of a weight we push separately
push --exclude '__pycache__' --exclude '*.pyc' --exclude '.git' \
     --exclude 'pretrained_model' \
     "${LOCAL}/EndoDAC/"   "${HPC_USER}@${HPC_HOST}:${EL_HOME}/code/EndoDAC/"
push --exclude '__pycache__' --exclude '*.pyc' --exclude '.git' \
     --exclude 'experiments' --exclude 'data/vrcaps_smoke' \
     "${LOCAL}/EndoGSLAM/" "${HPC_USER}@${HPC_HOST}:${EL_HOME}/code/EndoGSLAM/"
push "${LOCAL}/tools/" "${HPC_USER}@${HPC_HOST}:${EL_HOME}/code/tools/"
push "${LOCAL}/hpc/"   "${HPC_USER}@${HPC_HOST}:${EL_HOME}/code/hpc/"

echo "== weights =="
push "${LOCAL}/weights/depth_anything_vitb14.pth" \
     "${LOCAL}/weights/endodac_ckpt" \
     "${HPC_USER}@${HPC_HOST}:${EL_HOME}/weights/"

echo "== scenes (~1.2 GB) =="
# -a keeps the relative symlinks that point the three lighting conditions at
# one shared copy of the depth and mesh.
push --exclude 'depth_pred' "${LOCAL}/work/data/" "${HPC_USER}@${HPC_HOST}:${EL_DATA}/"

echo "== verification =="
remote "set -e
  cd ${EL_DATA}
  test \$(ls -d *_A *_B1 *_B2 2>/dev/null | wc -l) -eq 18
  for s in *_A *_B1 *_B2; do
    test \$(ls \$s/color/*.png | wc -l) -eq 200
    test \$(ls \$s/depth_gt/*.tiff | wc -l) -eq 200
    test \$(wc -l < \$s/pose.txt) -eq 200
    test \$(ls \$s/heldout/color/*.png | wc -l) -eq 8
  done
  echo 'data ok: 18 scenes x 200 frames + 8 heldout'
  test -f ${EL_HOME}/weights/depth_anything_vitb14.pth
  test -f ${EL_HOME}/weights/endodac_ckpt/depth_model.pth
  grep -q VRCapsDataset ${EL_HOME}/code/EndoGSLAM/scripts/main.py
  test -f ${EL_HOME}/code/EndoGSLAM/datasets/gradslam_datasets/vrcaps.py
  test -f ${EL_HOME}/code/EndoGSLAM/scripts/__init__.py
  echo 'code and weights ok'"
