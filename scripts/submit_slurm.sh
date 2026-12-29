#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "${1:?Expected a dataset root}" && pwd -P)
out=${ROP_PATCHMILP_MILP_RUNS:-runs}
if [[ -e "$out" ]]; then
  printf 'Choose a new ROP_PATCHMILP_MILP_RUNS directory. Existing run: %s\n' "$out" >&2
  exit 1
fi
mkdir -p "$out/logs"
dependency=
submit() {
  local stage=$1 job
  shift
  if [[ -n $dependency ]]; then
    set -- "--dependency=afterok:$dependency" "$@"
  fi
  job=$(sbatch --parsable --nodes=1 --ntasks=1 --cpus-per-task="${ROP_PATCHMILP_MILP_CPUS:-6}" \
    --time="${ROP_PATCHMILP_MILP_TIME:-24:00:00}" --job-name="rop-$stage" \
    --output="$out/logs/$stage-%A_%a.log" "$@" scripts/slurm_job.sh "$stage" "$root")
  job=${job%%;*}
  [[ $job =~ ^[0-9]+$ ]] || exit 1
  printf '%s %s\n' "$stage" "$job" | tee -a "$out/submission.log"
  dependency=$job
}
gpu=(--gres=gpu:1)
if [[ -n ${ROP_PATCHMILP_MILP_GPU_PARTITION:-} ]]; then
  gpu+=(--partition="$ROP_PATCHMILP_MILP_GPU_PARTITION")
fi
submit preflight
submit prepare --array=0-3%4
submit audit
submit train --array=0-7%4 "${gpu[@]}"
submit external "${gpu[@]}"
submit localise --array=0-3%4
submit merge
submit statistics
