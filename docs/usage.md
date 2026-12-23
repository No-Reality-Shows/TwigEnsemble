# Twig Ensemble v2.2 — usage guide

This release **extends**, rather than replaces, Twig Ensemble v2.1. The new ANY classification mode learns a positive-class OR-of-rules decision policy, while preserving all previously supported prediction modes, constraints, and updates. It retains sklearn-style estimators, structured tree-path rules, online sufficient-statistics updates, rule audits, rule/condition pruning, CPU/Numba backends, and the experimental CuPy inference backend.

> Research prototype. The model is **not** a validated system for credit, fraud, or other consequential decisions. Test on untouched, preferably out-of-time data, and conduct appropriate fairness/risk reviews before deployment.

## Getting started

Install the package in your environment from the repository root with
`python -m pip install -e ".[notebooks]"`. See the [project README](../README.md)
for dependency extras, examples, and packaging. Import the public API directly
from `twig_ensemble`. The [current notebooks](../notebooks/) demonstrate the
complete workflow.

## NEW in v2.2 — binary ANY / OR prediction and rule selection

**ANY mode is binary-only.** It learns an auditable **OR of positive-associated rules**:

- If **at least one** accepted rule triggers: return `positive_class`.
- If **none** triggers (including an empty model): return the other class. The class prior does **not** override the negative fallback.
- `predict_proba()` returns **hard one-hot 0/1 indicators**, not calibrated event probabilities. Use `predict()` to obtain the policy decision, and `predict_with_audit()` to identify matched rule IDs. `calibrate_probabilities()` is intentionally disabled in ANY mode.
- Default `selection_metric="auto"` is **F1**, evaluated on the proposed OR predictions, not the mean of rule probabilities. Allowed binary decision metrics also include `precision`, `recall`, `accuracy`, and `balanced_accuracy`; **log loss is disallowed** in ANY mode.
- A candidate must have smoothed `P(positive | rule) > P(positive)` on the **calibration** subset, i.e. *positive lift vs the global base rate*. It need not have `P(positive | rule) > 0.5`, important for imbalanced/rare outcomes. Optionally use `any_min_positive_probability=0.80` for an absolute floor. To require **held-out** individual-rule precision, add a rule constraint.
- At model capacity, the search may **replace** an existing rule. Otherwise each accepted rule must improve the OR-mode selection objective by more than `min_improvement` and satisfy **all** configured rule and ensemble constraints. Duplicate/fully redundant coverage usually has zero marginal gain and is rejected.
- The rule set is capped by `max_rules`. This is a **greedy rule-cover approximation**, not a guaranteed minimum-cardinality rule set. Larger `max_iter`, strict secondary gates, or different split seeds can change the selected policy.

```python
from twig_ensemble import TwigEnsembleClassifier, RuleConstraint

policies = [
    RuleConstraint("precision_floor", scope="rule", metric="precision",
                   positive_class=1, threshold=.85),
    RuleConstraint("min_support", scope="rule", metric="support", threshold=15),
    RuleConstraint("fpr_cap", scope="ensemble", metric="false_positive_rate",
                   positive_class=1, operator="<=", threshold=.10),
    RuleConstraint("loss_capture", scope="ensemble", target="y2",
                   metric="captured_positive_value_rate", positive_class=1,
                   direction="maximize", min_delta=0),
]

model = TwigEnsembleClassifier(
    prediction_mode="any", positive_class=1,  # last sorted class by default
    selection_metric="f1", max_rules=20, max_iter=200,
    constraints=policies, random_state=42,
)
model.fit(X_train, y_train, y2=loss_train)
labels = model.predict(X_test)
indicators = model.predict_proba(X_test)  # exact 0/1, NOT probabilities
rules = model.get_model_rules()
_, audit = model.predict_with_audit(X_test[:5])

# The same rule masks and constraints are used for updates and both pruning APIs:
model.partial_fit(X_new, y_new, y2=loss_new, discover=True)
# model.prune_weak_rules(X_selection, y_selection, y2_eval=loss_selection)
```

To target class `0`, use `positive_class=0`. A constraint without its own `positive_class` defaults to the ANY model's configured positive class. `get_model_rules()` includes `any_predicts_class`, `any_positive_probability`, and `any_positive_lift` alongside all original per-rule statistics. An individual rule's most likely class may still be the negative class on a rare-event dataset; positive *association* is assessed **relative to the baseline**, not by an argmax vote.

**Rule updates:** `calibrate()` and `partial_fit(..., discover=False)` update empirical statistics without modifying OR membership. Existing rules remain positive triggers even if their performance later drifts; automated retirement/reapproval is a future enhancement. Full rule and predicate pruning evaluate candidates using the OR semantics and enforce relevant gates.

**Consequential-decision caution:** OR models tend to trade increased recall for more false positives. Use a separate untouched, preferably temporal test set to evaluate coverage and false-positive rates, apply appropriate gate thresholds, and do not interpret observed fraud-loss capture as causal prevented loss.

## 1. Multiclass voting

```python
from sklearn.datasets import load_iris
from twig_ensemble import TwigEnsembleClassifier

X, y = load_iris(return_X_y=True)
clf = TwigEnsembleClassifier(
    prediction_mode="vote",   # "probability" (default), "vote", or binary-only "any"
    max_iter=100,
    max_rules=100,
    random_state=42,
)
clf.fit(X, y)
proba = clf.predict_proba(X[:5])  # fractions of triggered rules voting for each class
labels = clf.predict(X[:5])      # includes explicit tie-break logic
_, audit = clf.predict_with_audit(X[:3])
```

In `vote` mode, each *triggered* rule votes for the argmax class of its **smoothed empirical class distribution**. Each rule contributes one equal vote; its coverage or support does not multiply its vote. `predict_proba` gives fractions `votes_for_class / triggered_rules` (each row sums to 1). If **zero** rules fire, the fallback is the model's global class prior. For ties, `predict` compares the tied classes' **probability-aggregation estimates**, then uses the global class prior, then deterministic class ordering. The vote fractions themselves are **not adjusted to encode the tie-break**: in a tie, `np.argmax(predict_proba())` may differ from `predict()`.

**Important:** vote fractions are not calibrated event probabilities. `calibrate_probabilities()` is explicitly disallowed in voting mode; use probability aggregation and a separate calibration set if calibrated risk probability is needed.

Selection metrics: `selection_metric="auto"` uses `log_loss` for probability aggregation, **balanced accuracy** for voting, **F1** for binary ANY, and MSE for regression. Other values: classifier `log_loss` (not for ANY), `accuracy`, `balanced_accuracy`, and binary-only `precision`, `recall`, `f1`; regressor `mse`, `mae`, `r2`. `min_improvement` is compared in loss space after converting higher-is-better metrics appropriately. Therefore a voting-model rule is only accepted if it improves the *voting-mode* selection score.

**This is multiclass, not multilabel:** the classifier accepts a one-dimensional vector of mutually exclusive class labels. A multi-hot target matrix is not currently supported.

## 2. Rule and ensemble constraints

```python
import numpy as np
from twig_ensemble import TwigEnsembleClassifier, RuleConstraint

# X: numeric features; y: 0/1 fraud label; y2: observed nonnegative loss/amount
# All three arrays must have exactly the same number of records and row order.
policies = [
    # Rule itself must be sufficiently precise on the held-out selection data.
    RuleConstraint(name="fraud_precision", scope="rule", metric="precision",
                   positive_class=1, threshold=.85),
    RuleConstraint(name="minimum_support", scope="rule", metric="support",
                   threshold=15),
    # Rule's *matching* validation records must have mean monetary exposure >= 100.
    RuleConstraint(name="high_loss", scope="rule", target="y2", metric="mean",
                   threshold=100),
    # The whole ensemble's decisions must not exceed a false positive rate of 20%.
    RuleConstraint(name="fpr_cap", scope="ensemble", metric="false_positive_rate",
                   positive_class=1, operator="<=", threshold=.20),
    # Require no reduction in correctly captured positive-event y2 value.
    RuleConstraint(name="preserve_loss_capture", scope="ensemble", target="y2",
                   metric="captured_positive_value_rate", positive_class=1,
                   direction="maximize", min_delta=0),
]

clf = TwigEnsembleClassifier(
    prediction_mode="vote", max_iter=150, max_rules=100,
    constraints=policies, log_rejections=True, max_rejection_events=100,
    random_state=42,
)
clf.fit(X, y, y2=y2)   # data selection split is internal by default
rules = clf.get_model_rules()  # includes y2 summary and acceptance metrics
print(clf.constraint_rejections_) # counts of rule-stage vs ensemble-stage rejects
print(clf.events_[-1])           # acceptance/rejection/pruning/update events
```

Pass either a **list of `RuleConstraint` objects** or a list of dicts with equivalent fields. The list already supports an arbitrary number of constraints. **Every constraint must pass** (AND semantics). The primary selection metric must still improve by more than `min_improvement`; the secondary objectives are hard gates, not a replacement weighted objective. To relax the primary improvement gate, `min_improvement` can be adjusted, but this is **not** a utility-first implementation. This release intentionally does not optimize a weighted mixture of target losses. 

`scope="rule"` evaluates an individual candidate's match mask on the selection set. `scope="ensemble"` evaluates predictions from the *entire proposed rule set* (including a proposed replacement when at capacity). `target="y"` examines primary targets; `target="y2"` examines numeric secondary outcomes, never used for tree fitting. The tree bootstrap and target modeling are always driven by `y`. Both `y2` and `y2_eval` are **required during discovery** if any constraint targets `y2`.

**Hard bound**: `threshold=0.85, operator=">="` (default) requires value >= 0.85; `operator="<="` requires value <= threshold. **Incremental objective**: `min_delta=0.01, direction="maximize"` at ensemble scope requires *new_metric - current_metric >= 0.01* on the same validation set. `direction="minimize"` inverts the comparison. A single constraint may set both a threshold and a min_delta.

All constraints are checked in list order; evaluation stops at first failure. `log_rejections=True` optionally preserves up to `max_rejection_events` rejection records with **unique candidate IDs**. Accepted rules always record their own constraint measurements in `acceptance_metrics`, their source `candidate_id`, and a stable `rule_id`. `constraint_rejections_` aggregates rejection counts per stage. Old accepted measurements reflect their **selection-time** state; online recalibration does not retroactively reapprove a rule.

### Built-in metrics

| Scope | Target | Metric names | Meaning |
| --- | --- | --- | --- |
| Rule | `y` or `y2` | `support`, `coverage` | Number or fraction of selection records matched |
| Rule | class label `y` | `precision`, `recall`, `lift` | Fraction of matches positive, fraction of positives matched, precision / base positive rate. Set `positive_class` for multiclass |
| Rule | numeric `y` (regression) or `y2` | `mean`, `sum`, `std`, `mean_shift` | Numeric matched outcomes; mean_shift = matched mean − selection-population mean |
| Ensemble | class label `y` | `accuracy`, `balanced_accuracy`, `log_loss`, `precision`, `recall`, `f1`, `false_positive_rate`, `review_rate` | Evaluated on predicted decisions or probabilities. Class-specific metrics use `positive_class`; binary class defaults to last sorted label |
| Ensemble | regression `y` or numeric `y2` | `mse`, `mae`, `r2` | Primary regression predictions evaluated against chosen numeric target |
| Ensemble | `y2` | `selected_sum`, `selected_mean`, `selected_rate` | Aggregate numeric secondary outcomes among records selected by the proposed model's decision policy. For regressor, `decision_threshold` defines selection as predicted `y >= threshold`; for classifier, selected if predicted positive class or probability of positive class >= threshold |
| Ensemble | `y2` (classifier only) | `captured_positive_value`, `captured_positive_value_rate` | Sum of nonnegative `y2` for **true positives selected**, or fraction of nonnegative `y2` among all actual positives that is captured. Set `positive_class` |

`selected_sum` rewards selecting more records, including bad ones. Pair it with cost/FPR/review-rate constraints or a domain-appropriate custom utility. `captured_positive_value_rate` requires **nonnegative `y2`** and a reliable realized/modeled counterfactual for loss-prevention claims; using observed loss alone can be misleading when previously declined orders have no observed realized loss.

For classification, any rule's precision refers to its match mask for the specified class: it is **not** necessarily the dominant class that a rule votes for. Use a rule's `class_probabilities`, `dominant_class`, `n_matched`, and `acceptance_metrics` to investigate.

### Custom metrics: expandable to business utility

```python
from twig_ensemble import RuleConstraint

# Callable should be defined at module scope if you plan to pickle the estimator.
def conditional_average_amount(ctx):
    matches = ctx["mask"]   # valid for scope="rule"
    return float(ctx["y2"][matches].mean()) if matches.any() else float("nan")

policy = RuleConstraint(name="minimum_amount", scope="rule", target="y2",
                        metric=conditional_average_amount, threshold=50)
```

A `metric(context)` callback receives keys: `scope`, `target`, `y`, `y2`, `mask` (rule gates), `predictions` (ensemble gates, shape `n×n_classes` or `n×1`), `predicted_labels`, `positive_class`, `decision_threshold`, `classes`, and `model`. It should return one **finite** scalar (NaN rejects the candidate), make no state changes, and treat selection data as confidential. Each callback is evaluated repeatedly during search; prefer NumPy-vectorized logic.

## 3. Regression with `y2`

```python
from twig_ensemble import TwigEnsembleRegressor, RuleConstraint

policies = [
    RuleConstraint(name="good_margin_rules", scope="rule", metric="mean",
                   target="y2", threshold=60),
    RuleConstraint(name="margin_non_decrease", scope="ensemble", target="y2",
                   metric="selected_sum", decision_threshold=125,
                   direction="maximize", min_delta=0),
]
reg = TwigEnsembleRegressor(max_iter=100, max_rules=100,
                            constraints=policies, random_state=42)
reg.fit(X, y, y2=margin)
predicted_y = reg.predict(X_new)
print(reg.get_model_rules()[["logic", "mean", "y2_mean", "acceptance_metrics"]].head())
```

There is no categorical majority vote or ANY policy for continuous regression. `prediction_mode="vote"` or `"any"` raises a clear validation error for regression; continuous regression retains the original averaged matched-rule estimates, while **all applicable secondary gates and update machinery** are shared. A future *median-of-rules* or *quantile consensus* mode would be a separate design choice.

## 4. Fitting, external validation, updates and pruning

```python
# When you supply validation data explicitly, include aligned y2_eval.
clf.fit(X_train, y_train, y2=loss_train,
        X_eval=X_selection, y_eval=y_selection, y2_eval=loss_selection)

# Only update old rules and their y/y2 sufficient statistics, no new rules.
# Choose EITHER call below; do not count the same new batch twice:
clf.calibrate(X_new, y_new, y2=loss_new)
# OR the equivalent API with discovery explicitly disabled:
clf.partial_fit(X_new, y_new, y2=loss_new, discover=False)

# Update old rule stats and search for newly acceptable rules on a new batch:
clf.partial_fit(X_new, y_new, y2=loss_new, discover=True)

# Pruning also checks configured gates. Use separate, disjoint calibration
# and validation samples for condition-level pruning.
changes = clf.prune_rules(X_cal, y_cal, X_eval, y_eval,
                          y2_cal=loss_cal, y2_eval=loss_eval)
dropped = clf.prune_weak_rules(X_eval, y_eval, y2_eval=loss_eval)
```

`partial_fit` can initialize from even **one observation**, but defers discovering new rules if the batch contains fewer than 12 rows. For larger batches with internal validation, only the discovery/calibration portion is added to existing target statistics; the selection portion is held out. With `discover=False`, the *entire new batch* contributes statistics. When optional `y2` is missing during a **calibration-only** update, stored `y2` statistics remain unchanged; primary-target statistics still update.

`get_model_rules()` provides matched/exposure counts, class counts or regression moments, secondary numeric matched `y2` count/sum/mean/std, `acceptance_metrics`, and rule lineage. `model.events_` provides sequential in-memory audit events with version numbers, and `predict_with_audit` gives per-observation triggered rules and final model decision.

## 5. Design limitations and important trade-offs

1. **No multilabel prediction**; mutually exclusive multiclass supported. `y2` is currently a **single numeric array**, not multiple named auxiliary outcome columns. Multiple constraints can still share the same `y2`, use `y`, or use their own custom metrics. A later extension can accept `secondary_targets={"loss": ..., "margin": ...}`.
2. **Multiple hard gates can reject all rules.** If the starting ensemble violates a hard absolute ensemble threshold, some useful multi-rule paths may be blocked by sequential greedy acceptance. This implementation does not attempt constrained beam search or Pareto selection.
3. **Overfitting risk:** every additional rule and constraint repeatedly interrogates the same selection set. Acceptances are *not* statistically independent tests. The validation set is not the final performance estimate. Reserve an untouched out-of-time test set, especially in fraud and credit.
4. **Observed-outcome bias:** fraud/nonfraud and loss estimates may be censored/selected by historical human decisions. `captured_positive_value_rate` is a descriptive validation proxy, **not proof of prevented loss** or optimized ROI without causal assumptions.
5. **Rule recalibration != gate reapproval.** Rules can drift after `partial_fit`. You can re-assess gate values on fresh validation observations and use pruning; automated rule retirement/requalification is future work.
6. **Prediction mode choice:** changing `prediction_mode` after fitting does not retrain the selected ensemble. Train the model in the mode you'll deploy. ANY rules require selection-time positive-class association and cannot be ported directly to multiclass. In voting mode ties may lead to different `predict()` and `np.argmax(predict_proba())` results by design.
7. **Scalability:** rule discovery, selection, and y2 statistics are still CPU-only and in-memory. Numba accelerates prediction on CPU; CuPy fused prediction code remains experimental and untested on NVIDIA hardware in this environment. This release is not an out-of-core 10-million-record trainer.
8. **Custom metric portability:** user-defined functions should live in importable modules to serialize safely. No arbitrary code is evaluated from strings in the rule engine.

## Compatibility with Twig Ensemble v2

With **default parameters**, the enhanced source was checked against the original v2 implementation on fixed-seed Iris and diabetes experiments: matching selected rule counts and **identical predictions**. The new options are opt-in. Existing original 2022 source files are preserved; prior serialized pickles are not guaranteed compatible with this new source version.
