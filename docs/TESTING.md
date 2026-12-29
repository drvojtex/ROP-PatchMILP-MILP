# Testing

Install the development extra as described in the [quick start](../README.md#quick-start). All tests run on CPU without clinical images, model downloads, GPU access or a cluster.

```bash
ruff format --check src tests
ruff check src tests
python -m pytest
python -m pytest --cov --cov-fail-under=81 --cov-report=term-missing --cov-report=xml:coverage.xml
```

The suite checks patient grouping, manifest integrity, cache invalidation, wavelet alignment, patch gradients, threshold selection and patient-level specificity. It exercises the real torchvision architectures, a short training run with synthetic inputs, checkpoint selection, path constraints, tracing, attribution, mask metrics, report merging and paired statistics. The test weights are random and generated locally.

The localisation test processes the same synthetic image with two different reference masks. It checks that the predicted masks stay identical, recomputes IoU from the packed masks and verifies the pixel budgets. The statistical tests use synthetic paired predictions to distinguish image-level effects from patient-level effects.

The [workflow](../.github/workflows/ci.yml) requires at least 81% combined statement and branch coverage in pytest-cov. Coverage includes all package modules, including the vendored SSplain implementation. Ruff excludes the vendor directory to preserve the upstream source layout.

The workflow runs on pushes, pull requests and manual dispatch. Every successful test job uploads the coverage XML as a workflow artifact. Only a separate job on the default branch requests an OIDC token for Codecov. Pull requests have read-only repository access.
