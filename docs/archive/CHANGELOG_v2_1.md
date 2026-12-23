# v2.1 changes — November 2026

## New

- `prediction_mode="vote"` for multiclass classification. Each fired rule receives one hard vote. `predict_proba` returns raw class vote fractions; `predict` resolves ties via the original probability aggregation, then class prior, then class order. With no fired rules, class prior is returned.
- `selection_metric="auto"` selects log loss for probability classification, balanced accuracy for hard voting, and MSE for regression. Explicit metrics supported: classifier `log_loss`, `accuracy`, `balanced_accuracy`; regressor `mse`, `mae`, `r2`.
- `RuleConstraint` and `constraints=[...]` with multiple conditions, independently applied at `rule` and/or `ensemble` scope, evaluating primary `y` or optional continuous `y2`, with thresholds and optional stepwise improvement constraints (`min_delta`, maximize/minimize).
- Built-in rule metrics: support, coverage, precision, recall, lift, matched outcome mean/sum/std/mean_shift. Ensemble metrics: classification accuracy, balanced accuracy, log loss, precision, recall, F1, false-positive/review rate; regression metrics; selected y2 aggregates; positive-value capture.
- Custom callback metrics `metric(context)`; callable context includes aligned selection targets, match mask, class probabilities/prediction, and model metadata.
- Numeric `y2` matched count, sum, squared sum, mean, standard deviation, and exposure mean stored per rule; these are incrementally updated via `calibrate` and `partial_fit`.
- Rule lineage `candidate_id` and `acceptance_metrics`, stage-specific rejection counts, optional bounded rejection event logs, and criterion metadata in acceptance events.
- Constrained pruning: `prune_rules` and `prune_weak_rules` respect applicable gates on fresh selection data (additional `y2_cal` / `y2_eval` arguments).
- Explicitly external selection data supports aligned `y2_eval`.
- `partial_fit(..., discover=False)` uses all supplied fresh records for sufficient-statistic updates rather than reserving an unnecessary selection split.

## Preserved

- Default v2 probability aggregation / selection behavior. Compared original v2 and v2.1 with fixed-seed Iris and diabetes: identical accepted rule counts and predictions on those runs.
- Numba compiled CPU and experimental CuPy fused inference support. The hard-vote path uses one-hot values in the fused backends; CUDA has **not** been tested.
- Multiclass target classes remain mutually exclusive; **multilabel matrices are not supported**.
- Original legacy files are unchanged under `legacy/`. The earlier v2 notebook and docs remain in the package for reference.

## Known tradeoffs

- Conjunctions of strict gates can block all incremental additions. There is no Pareto/frontier exploration, weighted secondary objective, automated post-update rule reapproval, or multi-auxiliary-target dict in this iteration.
- Secondary objectives are evaluated on a repeatedly used selection set; external outcomes such as fraud loss can be censored by prior intervention policies.
- Continuous regression has no hard voting mode; only constraints are shared.
- Hard voting fractions are not calibrated probabilities; class inference and softmax probabilities can disagree in ties by design.
