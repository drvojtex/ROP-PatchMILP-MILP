# Testing

Install the development extra as described in the [quick start](../README.md#quick-start). All tests run on CPU without clinical images, model downloads, GPU access or a cluster.

```bash
ruff format --check src tests
ruff check src tests
python -m pytest
python -m pytest --cov --cov-report=term-missing --cov-report=xml:coverage.xml
```

The suite checks patient grouping, manifest integrity, cache invalidation, wavelet alignment, patch gradients, threshold selection and patient-level specificity. It exercises the real torchvision architectures, a short training run with synthetic inputs, checkpoint selection, path constraints, tracing, attribution, mask metrics, report merging and paired statistics. The test weights are random and generated locally.

Coverage includes all package modules and branches, including the vendored SSplain implementation. Ruff excludes the vendor directory to preserve the upstream source layout. The [workflow](../.github/workflows/ci.yml) runs on pushes, pull requests and manual dispatch. Every successful test job uploads the coverage XML as a workflow artifact. Only a separate job on the default branch requests an OIDC token for Codecov. Pull requests have read-only repository access.
