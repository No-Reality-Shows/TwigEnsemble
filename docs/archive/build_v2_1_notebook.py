from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[2] / "notebooks" / "archive"
nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))
M('''# Twig Ensemble v2.1 — voting, constraints, and secondary targets

This notebook exercises the **implemented** API rather than pseudocode. It includes multiclass voting on Iris, binary fraud-style rule and ensemble constraints against a simulated loss outcome (`y2`), incremental updating, a custom metric callback, and constrained regression. Uses only built-in/synthetic datasets; synthetic loss does **not** establish production risk performance.

**Guardrails:** selection data in `fit` is *repeatedly* used to accept candidates and is not an unbiased test score. The final test sets below are never passed to the model. Pure vote fractions are not calibrated probabilities. `y2` is numeric and observed/available for every relevant row.''')
C('''import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, mean_absolute_error, r2_score)

from twig_ensemble import TwigEnsembleClassifier, TwigEnsembleRegressor, RuleConstraint
SEED = 42
''')
M('''## 1. Iris: multiclass hard voting

Every triggered rule selects the class having its highest smoothed conditional probability. `predict_proba()` returns the class vote fractions. Ties in **`predict()`** are broken with the old probability aggregator, then the global prior. When **no** rules fire, predictions fall back to the global class prior. These vote fractions should not be interpreted as calibrated probabilities.''')
C('''Xi, yi = load_iris(return_X_y=True)
Xi_dev, Xi_test, yi_dev, yi_test = train_test_split(
    Xi, yi, test_size=.25, stratify=yi, random_state=SEED)

iris_vote = TwigEnsembleClassifier(
    max_iter=65, max_rules=80, min_support=3, random_state=SEED,
    prediction_mode="vote")
iris_vote.fit(Xi_dev, yi_dev)

iris_p = iris_vote.predict_proba(Xi_test)
print("Iris classes:", iris_vote.classes_)
print("Test probability shape:", iris_p.shape)
print("Vote-mode accuracy:", round(accuracy_score(yi_test, iris_vote.predict(Xi_test)), 3))
print("Accepted rules:", len(iris_vote.rules_))
print("First five vote fractions:")
display(pd.DataFrame(iris_p[:5], columns=[f"class_{c}" for c in iris_vote.classes_]))
print("First audit record:")
_, iris_audit = iris_vote.predict_with_audit(Xi_test[:1])
print({k: v for k, v in iris_audit[0].items() if k != "triggered_rules"})
print("Triggered IDs:", [r["rule_id"] for r in iris_audit[0]["triggered_rules"]][:15])
''')
M('''## 2. Binary fraud-like classification with multiple gates

Here `y` is a synthetic positive event and `y2` a synthetic nonnegative financial outcome. Five constraints are passed simultaneously. Both **individual rules** and the **whole candidate ensemble** must satisfy their own gates, *in addition* to an improvement in the model's primary selection metric.

- Rule gates: validation-set precision ≥ 0.70 for class 1, at least 9 validation matches, mean matched `y2` ≥ 65.
- Ensemble gates: false positive rate ≤ 0.28, and positive-event value capture must **not decrease** after adding/replacing a rule.

The `min_delta=0` constraint is an *incremental non-degradation* policy; use a positive delta to require strict improvement in financial value capture. `y2` statistics in `get_model_rules()` are measured on the separate calibration subset; acceptance-gate values are measured on the selection subset.''')
C('''X, y = make_classification(n_samples=950, n_features=10, n_informative=6,
                           weights=[0.78, 0.22], class_sep=1.3, random_state=21)
rng = np.random.default_rng(11)
y2 = rng.uniform(20, 100, len(y)) * (1 + 3 * y)
X_dev, X_test, y_dev, y_test, y2_dev, y2_test = train_test_split(
    X, y, y2, test_size=.25, stratify=y, random_state=SEED)

# A list of constraints is supported now (not just one).
policies = [
    RuleConstraint(name="rule_precision", scope="rule", metric="precision",
                   positive_class=1, threshold=0.70),
    RuleConstraint(name="rule_min_support", scope="rule", metric="support", threshold=9),
    RuleConstraint(name="rule_loss_exposure", scope="rule", target="y2",
                   metric="mean", threshold=65),
    RuleConstraint(name="ensemble_fpr", scope="ensemble", metric="false_positive_rate",
                   positive_class=1, operator="<=", threshold=0.28),
    RuleConstraint(name="ensemble_value_capture", scope="ensemble", target="y2",
                   metric="captured_positive_value_rate", positive_class=1,
                   direction="maximize", min_delta=0),
]

base_args = dict(max_iter=110, max_rules=100, max_batch_size=400,
                 random_state=SEED, min_support=6)
fraud_vote = TwigEnsembleClassifier(
    **base_args, prediction_mode="vote", constraints=policies,
    log_rejections=True, max_rejection_events=20)
fraud_vote.fit(X_dev, y_dev, y2=y2_dev)
fraud_p = fraud_vote.predict_proba(X_test)
print("Rules:", len(fraud_vote.rules_), "Rejections by stage:", fraud_vote.constraint_rejections_)
print("Test accuracy:", round(accuracy_score(y_test, fraud_vote.predict(X_test)), 3))
print("Test average precision (vote ranking, not calibrated):",
      round(average_precision_score(y_test, fraud_p[:, 1]), 3))
cols = ["rule_id", "logic", "n_matched", "class_probabilities", "y2_n_matched", "y2_mean", "acceptance_metrics"]
display(fraud_vote.get_model_rules()[cols].head(5))
print("Logged rejection example:")
print(next((event for event in fraud_vote.events_ if event["event"] == "reject"), "None"))
''')
M('''### Compare the same gates under probability aggregation

The accepted rule set can differ. By default, the classification selection metric is **log loss** for probability aggregation and **balanced accuracy** for voting. Set `selection_metric=` explicitly to override that default.''')
C('''fraud_prob = TwigEnsembleClassifier(
    **base_args, prediction_mode="probability", constraints=policies)
fraud_prob.fit(X_dev, y_dev, y2=y2_dev)
print(pd.DataFrame([
    {"mode": "vote", "rules": len(fraud_vote.rules_),
     "accuracy": accuracy_score(y_test, fraud_vote.predict(X_test))},
    {"mode": "probability", "rules": len(fraud_prob.rules_),
     "accuracy": accuracy_score(y_test, fraud_prob.predict(X_test))},
]).round(3))
''')
M('''## 3. Updating existing rules with new labeled `y2`

`calibrate()` and `partial_fit(..., discover=False)` update counts, target moments, and numeric `y2` aggregates without generating a new tree. When `discover=True`, fresh `y2` is also required if any active gate targets `y2`. In this illustration, the update comes from a part of the development set that wasn't used during the first fit; nothing is selected on the held-out test set.''')
C('''X_initial, X_update, y_initial, y_update, v_initial, v_update = train_test_split(
    X_dev, y_dev, y2_dev, test_size=.25, random_state=SEED, stratify=y_dev)
updated = TwigEnsembleClassifier(**base_args, constraints=policies, prediction_mode="vote")
updated.fit(X_initial, y_initial, y2=v_initial)
old_n = updated._global_secondary_n_
old_rules = len(updated.rules_)
updated.partial_fit(X_update, y_update, y2=v_update, discover=False)
print("Rules before/after calibration-only update:", old_rules, len(updated.rules_))
print("Global y2 observations before/after:", old_n, updated._global_secondary_n_)
print("Version:", updated.model_version_, "Recent event:", updated.events_[-1])

# To allow candidate discovery on a later batch:
# updated.partial_fit(X_new, y_new, y2=y2_new, discover=True)
# The model will internally reserve a separate selection subset from this new batch.
''')
M('''## 4. Custom metrics: one callback, list-ready interface

A callback receives a context dictionary and returns one finite metric. Available entries include `y`, `y2`, `mask`, `predictions`, `predicted_labels`, `classes`, `positive_class`, `decision_threshold`, `scope`, `target`, and `model`. For rule gates, `mask` identifies matching validation records. For ensemble gates, `predictions` contains candidate probabilities (or regression values as an N×1 array). Callbacks should not mutate model state.''')
C('''def mean_value_for_matched_rule(context):
    values = context["y2"]
    matched = context["mask"]
    return float(np.mean(values[matched])) if np.any(matched) else np.nan

custom_constraints = [
    RuleConstraint(name="custom_mean_exposure", scope="rule", target="y2",
                   metric=mean_value_for_matched_rule, threshold=60),
    RuleConstraint(name="rule_support", scope="rule", metric="support", threshold=5),
]
custom = TwigEnsembleClassifier(max_iter=35, random_state=SEED, constraints=custom_constraints)
custom.fit(X_initial, y_initial, y2=v_initial)
print("Accepted rules with custom metric:", len(custom.rules_))
print("Rejected by gate:", custom.constraint_rejections_)
''')
M('''## 5. Regression with secondary target constraints

Regression cannot use class voting (there are no classes to vote for). The existing prediction is an average of triggered rules' empirical **target means**, plus a global mean prior. The same gate interface applies: e.g., require candidate-rule average gross margin (`y2`) above a floor, and require total margin among **high predicted-y records** not to decrease. Here `decision_threshold` defines what “selected” means for continuous predictions.''')
C('''Xr, yr = make_regression(n_samples=600, n_features=7, noise=20, random_state=21)
y2r = np.maximum(1, 90 + Xr[:, 0] * 30)
Xr_dev, Xr_test, yr_dev, yr_test, y2r_dev, y2r_test = train_test_split(
    Xr, yr, y2r, test_size=.25, random_state=SEED)

reg_constraints = [
    RuleConstraint(name="min_margin", scope="rule", target="y2",
                   metric="mean", threshold=65),
    RuleConstraint(name="keep_selected_margin", scope="ensemble", target="y2",
                   metric="selected_sum", decision_threshold=110,
                   direction="maximize", min_delta=0),
]
reg = TwigEnsembleRegressor(max_iter=70, max_rules=90, random_state=SEED,
                            constraints=reg_constraints)
reg.fit(Xr_dev, yr_dev, y2=y2r_dev)
yp = reg.predict(Xr_test)
print("Regression R2:", round(r2_score(yr_test, yp), 3),
      "MAE:", round(mean_absolute_error(yr_test, yp), 3))
print("Accepted rules:", len(reg.rules_), "Gate rejections:", reg.constraint_rejections_)
display(reg.get_model_rules()[["rule_id", "logic", "mean", "y2_mean", "acceptance_metrics"]].head(5))
''')
M('''## 6. Using explicitly external validation sets (with aligned `y2_eval`)

Supplying an independent selection set is optional. If you do, pass both `y_eval` and `y2_eval` for secondary gated models, and **keep a separate untouched test set**. Avoid reusing the same validation records across many hyperparameter experiments.''')
C('''Xr_fit, Xr_sel, yr_fit, yr_sel, vr_fit, vr_sel = train_test_split(
    Xr_dev, yr_dev, y2r_dev, test_size=.20, random_state=21)
external_reg = TwigEnsembleRegressor(
    max_iter=22, max_rules=30, random_state=SEED, constraints=reg_constraints)
external_reg.fit(Xr_fit, yr_fit, y2=vr_fit,
                 X_eval=Xr_sel, y_eval=yr_sel, y2_eval=vr_sel)
print("External-validation run accepted", len(external_reg.rules_), "rules")
''')
M('''## 7. Next experiments

- Vary precision/support thresholds and measure rule count, coverage, and out-of-time performance on untouched data.
- Compare vote selection metrics (`balanced_accuracy`, `accuracy`, `log_loss`) and voting vs. probability; do not treat vote ratios as calibrated confidence.
- Test business utility with known interventions: y2 often has missing/censored potential outcomes after fraud declines, making naive value capture an observational proxy rather than causal savings.
- Test tighter constraints carefully; **all configured gates are ANDed**, so a model may accept zero rules. If the baseline violates a hard ensemble threshold, incremental search may get stuck even when a sequence of rules could eventually satisfy it.
- Try `backend="numba"` for compiled CPU inference. GPU/CuPy remains experimental and has not been CUDA-tested here.
- `prune_rules(..., y2_cal=..., y2_eval=...)` and `prune_weak_rules(..., y2_eval=...)` respect configured gates, but require fresh, separate calibration/validation data.
''')
nb.metadata = {"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
               "language_info":{"name":"python"}}
out=root/'Twig_Ensemble_v2_1_Voting_and_Constraints.ipynb'
nbf.write(nb,out)
print(out)
