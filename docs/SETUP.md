# Reproducing the study

Run the commands below from the repository root. Keep the datasets and generated reports on private storage. Use a fresh run directory for each experiment. The [protocol](PROTOCOL.md) specifies the analysis population.

## Environments

The research jobs used Python 3.11.5, PyTorch 2.4.0, torchvision 0.19.0, CUDA 12.4, OpenCV 4.9.0, scikit-learn 1.3.2 and scikit-image 0.23.2. The training scripts request one GPU per job. The original hardware included a 32 GB V100. GPU memory requirements depend on the batch size and the number of visible patches. The CPU path supports testing, preprocessing, localisation, statistics and small training runs.

For a new Linux CUDA environment, use a driver compatible with CUDA 12.4 and the matching PyTorch wheels. The CPU installation is in the [quick start](../README.md#quick-start). Wheel installations provide the runtime libraries. A system installation of OpenCV is unnecessary. Use a single OpenCV distribution per environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -c configs/constraints.txt -e '.[viz]'
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

[Training constraints](../configs/constraints.txt) pin compatible pip versions. The research cluster used environment modules. The NumPy and SciPy pins are compatible choices for the pip environment. For a managed cluster, load the equivalent modules, install the package with `python -m pip install --no-deps -e .` and check the imports on a compute node. Avoid installing headless OpenCV alongside a system OpenCV build. `viz` adds Matplotlib and Pillow for the optional figures.

## Inputs

Use the original filenames. Preserve the source data and annotations. The input root must be writable for the generated wavelet caches.

```text
datasets/
  ROP-VL/images/
    Normal/
    Stage 1 ROP/
    Stage 2 ROP/
    Stage 3 ROP/
  timkovic/images/
  ROP350/
    images/{train,test}/
    labels/{train,test}/
```

- [ROP-VL](https://doi.org/10.6084/m9.figshare.30143461) uses the numeric patient identifier before the first underscore. Other diagnosis folders are ignored.
- [Timkovic](https://doi.org/10.6084/m9.figshare.c.6626162.v1) uses the numeric patient prefix, diagnosis code `DG0` and device code `D1`, `D2` or `D3`. Preserve the other diagnosis files to identify mixed histories.
- [ROP350](https://github.com/xipingjia/SeBSNet#dataset-description) uses matching `IMAGES_*.png` names. Nonzero label values 64, 128, 192 and 255 identify line, ridge, fiber and retinal detachment. Read the [terms](https://github.com/xipingjia/SeBSNet#terms-of-use) and cite [Jia et al.](../CITATION.bib) when using ROP350. Keep all patient-level materials, including overlays, private.

## Freeze the split and verify weights

Use a separate environment for split generation. The same seed gives different patient assignments under scikit-learn 1.3.2 and 1.8.0. The independent split utility needs only the numerical stack and the local source tree. The verification flag checks the serialised manifest against the study SHA-256 before writing it. A different existing manifest is protected against overwrite.

```bash
export DATA_ROOT="$PWD/datasets"
python3.11 -m venv .venv-split
.venv-split/bin/python -m pip install -r configs/manifest.txt
PYTHONPATH=src .venv-split/bin/python -m rop_patchmilp_milp.data.make_stage123_split --data-root "$DATA_ROOT" --verify-study
python -m rop_patchmilp_milp.weights
bash scripts/run_stage.sh preflight "$DATA_ROOT"
```

Expected manifest SHA-256: `492b751b8f4c18eba131fba7fc6ddc5f4b169c3abd7346442768f0a1f16a26de`. The default path is `configs/rop_stage123_splits.json`. To place it elsewhere, export `ROP_PATCHMILP_MILP_SPLIT` for all stages. The weight utility downloads [MobileNetV3-Small ImageNet-1K V1](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) and checks the full digest before loading. For offline use, set `ROP_PATCHMILP_MILP_WEIGHTS` to a verified local copy. Preflight checks both input cohorts, patient separation, weights and all 350 annotation pairs.

## Run locally

Use Bash with the training environment active. Set `ROP_PATCHMILP_MILP_DEVICE=cpu` for CPU training. The default is CUDA. The cache and localisation stages accept four zero-based shard indices. The eight training indices map to global MobileNet folds 0–3 and Patch MIL folds 0–3 in that order.

```bash
set -e
for i in {0..3}; do bash scripts/run_stage.sh prepare "$DATA_ROOT" "$i"; done
bash scripts/run_stage.sh audit "$DATA_ROOT"
for i in {0..7}; do bash scripts/run_stage.sh train "$DATA_ROOT" "$i"; done
bash scripts/run_stage.sh external "$DATA_ROOT"
for i in {0..3}; do bash scripts/run_stage.sh localise "$DATA_ROOT" "$i"; done
bash scripts/run_stage.sh merge "$DATA_ROOT"
```

## Run on Slurm

After preparing the split and weights on shared storage, run this alternative from the login node. The launcher creates a fresh `runs/` or the directory set by `ROP_PATCHMILP_MILP_RUNS`. When Python is only available on compute nodes, prepare inputs in an interactive allocation and set `ROP_PATCHMILP_MILP_SETUP` to an absolute path to a private shell script that activates the environment in each job.

```bash
bash scripts/submit_slurm.sh "$DATA_ROOT"
```

The launcher uses `afterok` dependencies and up to four concurrent array tasks. Training and external classification request one GPU each. Other stages request CPUs. Set `ROP_PATCHMILP_MILP_GPU_PARTITION` if required. Set `SBATCH_ACCOUNT` or `SBATCH_PARTITION` through the local Slurm configuration. Use a CPU-capable default partition. Job defaults are six CPUs and 24 hours, adjustable with `ROP_PATCHMILP_MILP_CPUS` and `ROP_PATCHMILP_MILP_TIME`. Set `ROP_PATCHMILP_MILP_WORKERS` for the data loader and `ROP_PATCHMILP_MILP_THREADS` for CPU localisation. Both default to four.

Logs and job IDs are in `runs/logs/` and `runs/submission.log`. To recover an interrupted localisation shard, repeat its indexed stage with the original inputs and run directory, then repeat merge. Completed JSON/NPZ pairs are reused when the checkpoint selection hash agrees. Training refuses to overwrite an existing fold. Keep the same environment and inputs when resuming.

## Reports and statistics

| Output under `runs/` | Contents |
| --- | --- |
| `classification/{mobile,mil}/fold_*/` | Best weights, epoch history, thresholds, image and patient reports |
| `classification/selection.json` | Fold summaries and selected checkpoint hashes |
| `classification/timkovic.json` | External specificity by image, patient and device |
| `localisation/rop350.json` | Per-image masks' metrics, cohort summaries and paired controls |
| `localisation/cases/` | Per-case JSON and bit-packed NPZ masks |
| `statistics.json` | Paired tests, confidence intervals and adjusted p-values |

The Slurm chain includes statistics. For the original statistical versions, use Python 3.14.5 and the following CPU command after merging. It requires only NumPy and SciPy. Set `ROP_PATCHMILP_MILP_RUNS` consistently if using a different root.

```bash
python3.14 -m venv .venv-stats
.venv-stats/bin/python -m pip install numpy==2.4.6 scipy==1.17.1
PYTHONPATH=src .venv-stats/bin/python -m rop_patchmilp_milp.analysis.early_rop_statistics --runs runs > runs/statistics.json
```

[Analysis constraints](../configs/analysis-constraints.txt) also support a full Python 3.14 installation. Exact split verification and deterministic resampling do not guarantee bitwise agreement in GPU training, CPU model inference or time-limited MILP solves. Compare the solver status, gap and fallback indicators in the per-image reports.

## Visualisation

With the `viz` extra installed, inspect one local case. Replace the two paths with a matching archive and source image. Colours denote annotation only (pink), prediction only (cyan) and overlap (green).

```bash
python -m rop_patchmilp_milp.analysis.figures "$MASK_ARCHIVE" "$RGB_IMAGE" runs/overlay.png --method current
```

The archive contains one array per method. Decode a mask with `np.unpackbits(array, axis=-1, count=720)`. Use the method keys in the report's `method_labels` table.
