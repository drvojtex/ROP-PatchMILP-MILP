#!/usr/bin/env bash
# Run from the repository root with the Python environment activated.
set -euo pipefail
umask 077
stage=${1:?Expected a stage}
root=${2:?Expected a dataset root}
index=${3:-${SLURM_ARRAY_TASK_ID:-0}}
device=${ROP_PATCHMILP_MILP_DEVICE:-cuda}
out=${ROP_PATCHMILP_MILP_RUNS:-runs}
workers=${ROP_PATCHMILP_MILP_WORKERS:-4}
localise=(python -u -m rop_patchmilp_milp.analysis.early_rop350_eval --dataset "$root/ROP350"
    \
      --classification-root "$out/classification" --output "$out/localisation")
prepare=(python -u -m rop_patchmilp_milp.early_rop_precompute --data-root "$root")
case "$stage" in
  preflight)
    "${prepare[@]}" --check-manifest
    "${localise[@]}" --preflight
    ;;
  prepare) "${prepare[@]}" --shard "$index" --shards 4 ;;
  audit) "${prepare[@]}" --audit ;;
  train)
    [[ $index =~ ^[0-7]$ ]] || exit 2
    variant=mobile
    batch=4
    if (( index >= 4 )); then
      variant=mil
      batch=2
    fi
    python -u -m rop_patchmilp_milp.early_rop_train --variant "$variant" --fold "$((index % 4))" \
      --data-root "$root" --output-root "$out/classification" \
      --batch-size "$batch" --workers "$workers" --device "$device"
    ;;
  external)
    python -u -m rop_patchmilp_milp.early_rop_cv --root "$out/classification" \
      --data-root "$root" --workers "$workers" --device "$device"
    ;;
  localise) "${localise[@]}" --shard "$index" --shards 4 --threads "${ROP_PATCHMILP_MILP_THREADS:-4}" ;;
  merge) "${localise[@]}" --merge ;;
  statistics)
    python -m rop_patchmilp_milp.analysis.early_rop_statistics --runs "$out" > "$out/statistics.tmp"
    mv "$out/statistics.tmp" "$out/statistics.json"
    ;;
  *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
