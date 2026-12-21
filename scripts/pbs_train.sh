#!/bin/bash
# Train RedNet on SUN RGB-D as a PBS job. Submit from the repo root on the cluster:
#   qsub scripts/pbs_train.sh
#   qsub -v BACKBONE=resnet34 scripts/pbs_train.sh
# Extra train flags can go in EXTRA, e.g. -v EXTRA="--epochs 5 --patience 0".
#PBS -N rednet_train
#PBS -q gpu
#PBS -l walltime=24:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=16gb:scratch_local=20gb
#PBS -m ae

set -eo pipefail
BACKBONE=${BACKBONE:-resnet50}
REPO=${PBS_O_WORKDIR}
RESULTS=${REPO}/runs/rednet-${BACKBONE}
DATA_SRC=${REPO}/dataset/SUN_RGBD-master
DATA=${SCRATCHDIR}/SUN_RGBD-master

# clean scratch on exit; metrics/checkpoint/log are written under REPO
trap 'clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

# the environment lives in the shared home (built once with uv); data is copied to fast scratch
mkdir -p "${RESULTS}"
cp -r "${DATA_SRC}" "${SCRATCHDIR}/"
cd "${REPO}"
export PATH="${PBS_O_HOME:-$HOME}/.local/bin:$PATH"
nvidia-smi -L || true

uv run python -m train --backbone "${BACKBONE}" --data-dir "${DATA}" \
    --out-dir "${RESULTS}" --workers 4 --device cuda \
    --amp --batch-size 5 --lr 2e-3 --epochs 1500 \
    ${EXTRA:-} \
    2>&1 | tee "${RESULTS}/train.log"
