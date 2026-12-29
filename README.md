# ROP-PatchMILP-MILP

[![CPU tests](https://github.com/drvojtex/ROP-PatchMILP-MILP/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/drvojtex/ROP-PatchMILP-MILP/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/drvojtex/ROP-PatchMILP-MILP/branch/master/graph/badge.svg)](https://codecov.io/gh/drvojtex/ROP-PatchMILP-MILP)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-blue)](https://www.python.org/)

**Weakly Supervised Lesion Localisation in Retinopathy of Prematurity Using Multiple Instance Learning and Graph Optimisation**

Can image-level diagnoses help locate a thin retinal lesion? ROP-PatchMILP-MILP trains two classifiers on ROP-VL to distinguish normal images from stages 1–3 of retinopathy of prematurity (ROP). It evaluates localisation against expert masks on ROP350.

- **Global MobileNet** processes the entire 720 × 720 image. Grad-CAM and SSplain provide attribution maps.
- **Patch MIL** uses a shared MobileNetV3-Small encoder for overlapping 112 × 112 patches. The eight strongest patch logits determine the image score.
- **Graph optimisation** links patches into a path and traces a pixel mask along a wavelet contrast map. This step uses the trained MIL scores at inference time.

Both classifiers use RGB and the same image-derived wavelet channel. The [study protocol](docs/PROTOCOL.md) describes the selection rules, controls and statistical tests.

![Graphical abstract showing high-scoring patches, joint patch and link selection and the estimated lesion mask](docs/figures/graphical_abstract.png)

*Graphical abstract of the manuscript. The retinal field is schematic.*

## Required citation

**Every use of ROP-PatchMILP-MILP requires citation of the article**, including private research and use of modified code. Record the citation in your project documentation and include it in any outputs that use the work or report its results. See [Section 2.1 of the licence](LICENSE) and [CITATION.bib](CITATION.bib).

<details>
<summary>BibTeX for the manuscript in preparation</summary>

```bibtex
@unpublished{ROP-PatchMILP-MILP,
  author = {Drahy, Vojtech and Marik, Radek and Honetschlägerova, Eva and Lensu, Lasse and Kozner, Pavel and Kälviäinen, Heikki},
  title = {Weakly Supervised Lesion Localisation in Retinopathy of Prematurity Using Multiple Instance Learning and Graph Optimisation},
  note = {Manuscript in preparation}
}
```

</details>

After publication, cite the published version and include its DOI if assigned. The citation requirement applies to ROP-PatchMILP-MILP's own work. The separate MIT terms govern SSplain.

## Quick start

From the repository root, use Python 3.11 on a CPU machine. These tests use synthetic images and locally initialised networks.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c configs/constraints.txt -e '.[dev]'
python -m pytest --cov --cov-report=term --cov-report=xml:coverage.xml
```

[Installation and reproduction](docs/SETUP.md) covers the exact split, GPU training, Slurm, evaluation and figures. [Testing](docs/TESTING.md) covers linting, coverage and CI.

## Repository

| Path | Contents |
| --- | --- |
| [src/rop_patchmilp_milp](src/rop_patchmilp_milp) | Data, wavelet preprocessing, classifiers and graph optimisation |
| [src/rop_patchmilp_milp/analysis](src/rop_patchmilp_milp/analysis) | Localisation, controls, statistics and figures |
| [configs](configs) | Dependency constraints for split generation, training and analysis |
| [scripts](scripts) | Local stages and Slurm arrays |
| [tests](tests) | CPU tests with synthetic inputs |
| [docs](docs) | Study protocol and usage |

## Data availability

Obtain the data from [ROP-VL](https://doi.org/10.6084/m9.figshare.30143461), [Timkovic et al.](https://doi.org/10.6084/m9.figshare.c.6626162.v1) and [ROP350](https://github.com/xipingjia/SeBSNet#download). Follow each provider's terms. ROP350 is restricted to non-commercial academic research. Its authors prohibit redistribution and require **citation of Jia et al.** in publications and presentations using the data.

The [bibliography](CITATION.bib) includes the data descriptors and method references.

## Licence

The [ROP-PatchMILP-MILP Noncommercial Research License 1.0](LICENSE) permits noncommercial research and related teaching. **Commercial use is prohibited**, including internal business use, paid services and research for commercial products. The restriction applies regardless of the user's institutional status.

The bundled [SSplain implementation](src/rop_patchmilp_milp/analysis/ssplain_vendor/UPSTREAM.txt) remains under its [MIT licence](src/rop_patchmilp_milp/analysis/ssplain_vendor/LICENSE). Datasets, dependencies and pretrained weights have separate terms.

Research software for retrospective evaluation. No clinical use is intended.
