#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -n ${ROP_PATCHMILP_MILP_SETUP:-} ]]; then
  source "$ROP_PATCHMILP_MILP_SETUP"
fi
srun bash scripts/run_stage.sh "$@" 2>&1 | python -u -m rop_patchmilp_milp.timestamp_log
