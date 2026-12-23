# Changelog

## 2.2.0 — package release preparation

* Organize the existing v2.2 engine into an installable `twig_ensemble` package.
* Add project metadata, optional dependencies, distribution builds, CI and migration instructions.
* Keep the public imports and model behavior unchanged; add package and serialization smoke tests.
* Move examples, notebooks, synthetic data and legacy source into dedicated directories.

### Model features in v2.2

- `prediction_mode="any"` is a binary-only OR rule ensemble. Any accepted rule triggering returns the selected `positive_class`, otherwise the negative class.
- `positive_class` explicitly chooses the positive label (default last sorted class). Works with `0`, `1`, and other binary labels.
- Candidate discovery remains bootstrap/tree-path based; **acceptance uses the OR aggregation** on selection data, including at-capacity replacements and secondary ensemble constraints.
- Default ANY `selection_metric="auto"` resolves to F1. Binary `precision`, `recall`, and `f1` are available as selection objectives; `log_loss` is not allowed in ANY mode.
- Candidate calibration gate requires positive-class lift above base prevalence, plus optional `any_min_positive_probability`. Existing general-purpose `RuleConstraint`s apply unchanged.
- Rule-level and ensemble-level constraints, updates, full-rule pruning, and condition simplification work with ANY predictions.
- NumPy, Numba, and experimental CuPy inference have ANY support. **CUDA pathway not validated on a GPU.**
- Audits identify the positive class and show OR policy explanations. Rule records expose `any_positive_probability` and lift.

For previous release notes and historical verification see [v2.2](docs/archive/CHANGELOG_v2_2.md),
[v2.1](docs/archive/CHANGELOG_v2_1.md), and [v2 benchmark notes](docs/archive/BENCHMARK_NOTES.md).
Those are historical results, not new release benchmarks.
