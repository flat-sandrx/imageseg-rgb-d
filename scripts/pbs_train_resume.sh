#!/bin/bash
# Train RedNet on SUN RGB-D as a PBS job. Submit from the project root on the cluster:
#   qsub -v BACKBONE=resnet34 scripts/pbs_train_resume.sh
#   qsub -v BACKBONE=resnet50,EXTRA="--epochs 100 --batch-size 8" scripts/pbs_train_resume.sh
# Re-submitting the same command resumes from runs/rednet-<backbone>/last.pt (--resume).
# Optional vars: DATA (dataset root, default $PBS_O_WORKDIR/dataset/SUN_RGBD-master).
# Prereqs (once, on the frontend): .venv built from requirements.txt, dataset copied,
#   TORCH_HOME=$PWD/torch_cache python scripts/fetch_weights.py   (jobs have no internet)
#PBS -N rednet_train
#PBS -q gpu
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_89:mem=24gb:scratch_local=40gb
#PBS -m ae

set -eo pipefail
: "${BACKBONE:?set BACKBONE=resnet18|resnet34|resnet50 (qsub -v BACKBONE=...)}"
REPO=${PBS_O_WORKDIR}
DATA=${DATA:-${REPO}/dataset/SUN_RGBD-master}
RESULTS=${REPO}/runs/rednet-${BACKBONE}

# always copy results out of scratch, even if the job is killed at the walltime
trap 'mkdir -p "${RESULTS}"; cp -r "${SCRATCHDIR}/out/." "${RESULTS}/" || true; clean_scratch 2>/dev/null || rm -rf "${SCRATCHDIR:?}"/*' EXIT

mkdir -p "${SCRATCHDIR}/out"
# chained jobs: pick up the previous run's checkpoints so --resume continues it
if [ -f "${RESULTS}/last.pt" ]; then cp -r "${RESULTS}/." "${SCRATCHDIR}/out/"; fi
cp -r "${DATA}" "${SCRATCHDIR}/data"      # dataset on fast local scratch
cd "${REPO}"
export TORCH_HOME="${REPO}/torch_cache"    # offline ImageNet weights
source "${REPO}/.venv/bin/activate"
nvidia-smi -L || true

python -m train --backbone "${BACKBONE}" --data-dir "${SCRATCHDIR}/data" \
    --out-dir "${SCRATCHDIR}/out" --workers 4 --amp --resume ${EXTRA:-}
