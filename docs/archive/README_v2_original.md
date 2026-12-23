# Twig Ensemble v2 — research prototype

A refactor of the user's 2022 TwigEnsembleClassifier and TwigEnsembleRegressor: **decision-tree-to-independent-rule discovery**, validation-based greedy rule selection, inspectable rule conditions and audit trails, plus **incremental rule-statistics updating**. The original source files are not modified; copies are in `legacy/` for reference.

## Quick start

```bash
pip install -r requirements.txt
pytest -q test_twig_ensemble.py
```

Open `Twig_Ensemble_v2_Experiments.ipynb` in Jupyter; it uses offline scikit-learn datasets. The notebook imports the new `twig_ensemble.py` module from the same directory.

```python
from twig_ensemble import TwigEnsembleClassifier, TwigEnsembleRegressor

clf = TwigEnsembleClassifier(max_iter=250, max_rules=400,
                             random_state=42, backend="numpy")
clf.fit(X_initial, y_initial)
clf.partial_fit(X_new, y_new)          # update rule counts + discover new rules
clf.calibrate(X_next, y_next)          # update existing counts only; no discovery
probabilities = clf.predict_proba(X_test)
labels, audit = clf.predict(X_test[:3], return_audit_trail=True)
rules = clf.get_model_rules()

reg = TwigEnsembleRegressor(max_iter=200, max_rules=400, random_state=42)
reg.fit(X_initial_reg, y_initial_reg)
reg.partial_fit(X_new_reg, y_new_reg, discover=False)  # refresh statistics only
reg_rules = reg.get_model_rules()  # includes mean, variance and histogram
```

## Design and changes

**Rule representation**: Each rule is a normalized conjunction of `(feature_index, <= or >, exact_tree_threshold)` tuples. No `eval`, no string execution, no rounded thresholds, and repeated/nested bounds are simplified. Human-readable text is derived from structured conditions. Rule IDs remain stable when their conditions are simplified, and modification events are retained.

**How tree rules are discovered**: Fit many small bootstrap decision trees on randomized feature subsets, extract root-to-leaf paths, canonicalize/deduplicate, and test each candidate against the *whole ensemble* on a held-out selection set. There is no single-configuration `GridSearchCV` per tree. Balanced or mixed bootstrap sampling can improve discovery of rare classes; the conditional target statistics are always measured on an independent calibration subset, so balanced tree discovery does **not** automatically corrupt the estimated class base rate.

**Classifier sufficient statistics**: Each rule has `class_counts`, `exposure_class_counts` (matched and all-exposed class counts), `n_matched`, `n_seen` and derived smoothed `P(class | rule)`. Output is a normalized average of triggered rule probability vectors and a weighted global prior. The model trains via held-out log loss; optional `selection_weighting="balanced"` focuses selection on minority classes. Raw probabilities still require out-of-sample calibration checks; `calibrate_probabilities(X_new_validation, y_new_validation)` offers optional temperature scaling.

**Regressor sufficient statistics**: Each rule has `n_matched`, `n_seen`, `sum_y`, `sum_y2`, a fixed-bin target histogram, derived mean and variance, plus per-rule exposure moments for measuring conditional shifts. The target histogram bins are established from the initial calibration set, then updated additively. These are approximate distributions (histograms), not exact preserved samples or exact arbitrary quantiles. The regressor optimizes held-out MSE; `.score()` returns R².

**Incremental update**: `.calibrate()` touches no rule conditions and updates all existing rule counts/moments on each labeled observation, with an optional decay factor for drift. `.partial_fit()` partitions new data into (a) discovery data, (b) candidate calibration data and (c) selection holdout, refreshes existing statistics on (a+b), and adds/replaces rules if they improve ensemble validation loss. An existing rule never needs to be rediscovered to have its predictions refreshed. `n_samples_seen_` counts the rows used to update statistics (not selection holdout). Repeatedly supplying the *same* batch will count it repeatedly; the caller must handle deduplication.

**Rules and pruning**: `.prune_rules(X_cal, y_cal, X_eval, y_eval)` greedily **removes conditions from a rule** and recalibrates each simplified candidate before accepting if ensemble validation loss does not get worse. `.prune_weak_rules(X_eval, y_eval)` removes whole rules that are not beneficial. Changing conditions makes historic matched-population statistics invalid; simplified rules **reset** statistics from `X_cal`. This version does not automatically join conditions across different rules. Both pruning methods require validation data disjoint from the data used to fit/calibrate alternatives.

**Audit**: `.predict_with_audit(X, max_rows=100)` returns per-observation triggered rule IDs, human-readable logic, effective support, and class-conditional probability vector or regression mean. Per-rule class lift against the rule’s own exposure population, and regression conditional mean shifts, are also available. `model_version_` and `events_` record rule additions, replacements, updates and pruning. `get_model_rules()` exposes target sufficient statistics. These are *rule-level explanations*, not necessarily causal reasons for outcomes.

**Speed**: Predictions process data in chunks, and candidate selection adjusts cached aggregate sums instead of recomputing all accepted rules for every new candidate. Tree discovery can be parallel with `n_jobs`. Backends:

- `backend="numpy"` — default, no extra packages; compact inference memory, except selection mask cache.
- `backend="numba"` — optional compiled CPU rule evaluation + parallel CPU inference (tested in this environment); first call has JIT compile overhead.
- `backend="cupy"` — **experimental, untested in this environment**; optional NVIDIA CUDA inference / rule-condition evaluation only, using a **single fused `RawKernel`** per inference batch to evaluate compiled predicates on the GPU. Tree fitting, bootstrap rule generation, global recalibration and ensemble selection are still CPU-bound. No GPU performance claim is made. Requires compatible CuPy and CUDA environment.

**Scaling caveat**: 10,000 rules × 10 million rows is up to 100 billion rule checks before considering rule depth; neither a GPU flag nor this prototype guarantees practical performance. Real scaling would need predicate compilation / shared condition indexing, batched bitmaps or specialized GPU kernels, candidate screening, approximate/distributed evaluation, streaming updates, and strict memory budgeting. This prototype supports chunked *prediction* but still materializes training splits and selection masks; it is not yet an out-of-core, 10-million-row trainer.

## Important differences from the 2022 classes

| Earlier behavior | v2 behavior |
| --- | --- |
| Classifier rules partitioned by winning class | Every rule estimates the **full class distribution**; single global `max_rules` cap |
| `n_twigs_per_class`, `n_twigs` | `max_rules` (not a 1:1 equivalent for classifier) |
| Per-rule precision / MAPE kept as evaluation weight | Per-rule empirical class counts, or regression moments + histogram |
| `eval` of a string logic expression | Typed, exact-threshold rule predicates |
| Re-fit rules during `partial_fit`; old statistics unchanged | Update existing sufficient statistics, optionally discover new rules |
| Repeated CV/GridSearchCV per random tree | Single randomized small tree per bootstrap attempt; independent validation selection |
| Classifier `predict_proba` may not sum to 1 | Proper row-normalized probability vectors, with separate calibration option |
| Often fill regression non-matches with 0 / current-batch mean | Stable global target mean or class prior fallback |
| `get_model_rules()` included rule-specific CV scores | Includes support, full target summary, conditions, version, acceptance gain |
| Inconsistent error checks and global RNG | Explicit validation, reproducible seeded RNG, scikit-learn BaseEstimator API |

**No binary compatibility is promised with the original pickles or old constructor arguments.** To migrate, import the new class and retrain. The legacy source is saved in `legacy/` so original scripts and models can be evaluated separately.

## Evaluation methodology

1. Reserve a truly **untouched test set**, and preferably evaluate on a time-based or out-of-time holdout for fraud/credit. Avoid leaking user IDs or repeat entities across splits.
2. `fit` uses discovery/calibration/selection subsets internally. The selection subset is used repeatedly to choose rules and is *not* an unbiased generalization estimate. For `partial_fit`, supply genuinely new labeled batches; optionally supply a separate selection set via `X_eval, y_eval`.
3. Measure accuracy/AP/log loss/Brier/calibration curves for classification, RMSE/MAE/R² for regression, not simply rule precision or number of accepted rules. For rare-event work, inspect expected cost at the *decision threshold*.
4. Monitor support, class counts and rule coverage across batches. A rule with 3 observations is not as trustworthy as one with 3,000. Decay reduces effective sample size; calibrate it carefully.
5. Bench CPU training/inference and memory separately, and compare to decision trees, random forests, histogram gradient boosting, and (eventually) RuleFit/EBMs. Compare auditability as well as predictive quality.
6. For regulated decisions, add lineage/data-version tracking, protected-attribute checks, drift/PSI monitoring, policy overrides, manual review, model governance, and security controls before production deployment.

## Current limitations / follow-on work

- No categorical input processing or missing-value policy: numerical finite arrays are required. Add preprocessing in a Pipeline and save schema/version.
- No `sample_weight` or group-aware CV, no replay buffer or persistence to a database, no decision-threshold optimization.
- New rule discovery is still a greedy, sequential, multiple-comparison search on a repeatedly used holdout; can overfit. Independent test evaluation is essential.
- Rule simplification is backward ablation only, not synthesis of new multi-rule combinations. No globally optimal rule-set guarantee.
- Greedy rule selection stores cached validation masks proportional to `validation_rows × accepted_rules` (capped selection rows by default); memory grows with rule count.
- Regression histograms are fixed bins; if target distribution drifts far outside initial quantiles, re-bin with source data or use a mergeable quantile sketch.
- CuPy path has not been tested on a CUDA GPU; `numba` is the recommended optional backend at this stage.
- The generated `events_` log is in-memory; for externally verifiable audits, persist it to a versioned, append-only store with artifact hashes and data source IDs.

**Small batches:** `calibrate()` can update counts on a single new observation. `fit` requires at least 12 records for the split strategy, but `partial_fit` can initialize and update from **one record** (deferring rule discovery until a batch has at least 12). Set `min_support=1` to explore very small discovery sets, but results will have high sampling uncertainty.
