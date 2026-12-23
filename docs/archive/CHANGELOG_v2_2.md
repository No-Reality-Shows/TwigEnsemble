# Twig Ensemble v2.2 — ANY-mode classification

## New

- `prediction_mode="any"` is a binary-only OR rule ensemble. Any accepted rule triggering returns the selected `positive_class`, otherwise the negative class.
- `positive_class` explicitly chooses the positive label (default last sorted class). Works with `0`, `1`, and other binary labels.
- Candidate discovery remains bootstrap/tree-path based; **acceptance uses the OR aggregation** on selection data, including at-capacity replacements and secondary ensemble constraints.
- Default ANY `selection_metric="auto"` resolves to F1. Binary `precision`, `recall`, and `f1` are available as selection objectives; `log_loss` is not allowed in ANY mode.
- Candidate calibration gate requires positive-class lift above base prevalence, plus optional `any_min_positive_probability`. Existing general-purpose `RuleConstraint`s apply unchanged.
- Rule-level and ensemble-level constraints, updates, full-rule pruning, and condition simplification work with ANY predictions.
- NumPy, Numba, and experimental CuPy inference have ANY support. **CUDA pathway not validated on a GPU.**
- Audits identify the positive class and show OR policy explanations. Rule records expose `any_positive_probability` and lift.

## Verification

- 18 unit/integration tests passed (`python -m pytest -q tests`), including new OR/no-match semantics, a nonstandard positive label, small rule sets, `y2` gatekeeping, updates, pruning, and Numba consistency.
- Updated v2.2 Jupyter notebook executed from start to finish; shows previous Iris voting, regression, constraints, and the new binary ANY tests.
- Default v2.1 and v2.2 settings produced exactly matching predictions and accepted rule counts in fixed-seed comparisons for Iris probability and voting classification and synthetic regression.
- Additional quick-start ANY example ran successfully, learning a two-rule approximation on a simple synthetic target. These are illustrative results, not generalized benchmarks.

## Important limitations

- `predict_proba()` in ANY mode yields **hard one-hot decision indicators**, not calibrated probabilities. Calibration via temperature is disallowed.
- Greedy acceptance can get stuck, especially when hard ensemble constraints require multiple new rules to improve together. It does not guarantee the mathematically smallest rule set.
- Rule counts and statistics update after `partial_fit`, but old rules are not automatically retired if their current lift drops.
- Inference can be GPU accelerated experimentally, but discovery and rule selection remain CPU-bound/in-memory.
