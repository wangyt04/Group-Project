#!/bin/bash
set -euo pipefail

export EL_HOME="${HOME}/endolight"
export EL_CODE="${EL_HOME}/code"
export EL_WEIGHTS="${EL_HOME}/weights"
export EL_LOGS="${EL_HOME}/logs"
export EPHEMERAL=/rds/general/user/yl15425/ephemeral
export EL_DATA="${EPHEMERAL}/endolight/data/vrcaps"
export EL_RUNS="${EPHEMERAL}/endolight/runs"
export PATH="/opt/pbs/bin:${PATH}"   # qsub is not on the default login PATH

if ! command -v module >/dev/null 2>&1; then
  set +eu
  source /etc/profile.d/modules.sh
  set -eu
fi
module use /sw-eb/modules/all
module load miniforge/3
if [ ! -x "${HOME}/miniforge3/bin/conda" ]; then
  miniforge-setup
fi
eval "$("${HOME}/miniforge3/bin/conda" shell.bash hook)"
module load CUDA/12.1.1

# L40S is Ada (sm_89). CUDA 11.x nvcc cannot target it, which is why both
# repositories are pinned to torch 2.1.0+cu121 here rather than the versions in
# their own requirements files.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export OPENCV_IO_ENABLE_OPENEXR=1

mkdir -p "${EL_HOME}" "${EL_CODE}" "${EL_WEIGHTS}" "${EL_LOGS}" "${EL_DATA}" "${EL_RUNS}"
