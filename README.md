# Twig Ensemble

**A trainable, auditable rule engine for classification and regression.**

Twig Ensemble learns an interpretable collection of decision rules from historical data. Instead of requiring teams to write and maintain every rule manually, it discovers candidate rules, evaluates their contribution to the model, and retains rules that improve the selection objective and satisfy optional business constraints.

The result is both a machine learning model and a data-driven rule engine: you can inspect the learned rules, trace a prediction back to the rules that fired, update their empirical statistics as new observations arrive, and discover or prune rules without necessarily rebuilding the entire model.

Twig is designed for problems where predictive performance matters **alongside explainability, maintainability, and control over the decision policy** — for example fraud detection, credit risk research, transaction review, operational triage, and other rule-driven workflows.

**Version 2.2.0 · Research prototype · Apache 2.0**

## How it works

```text
Historical labeled data
        |
        v
Bootstrap samples -> shallow decision trees -> explicit candidate rules
        |
        v
Estimate rule statistics on separate calibration data
        |
        v
Selection data: primary objective + optional rule/ensemble constraints
        |
        v
Learned rule ensemble -> predictions + individual decision audit trails
        ^
        |
Fresh labeled observations -> recalibrate, discover, or prune
```

Each candidate is a conjunction of feature conditions extracted from a tree path. The model evaluates candidates individually and greedily adds or replaces rules when they improve its selection objective and pass configured gates. At inference time, the accepted rules are evaluated directly; the fitted bootstrap trees are not needed.

The audit trail therefore describes the **actual decision logic**, not a separate post-hoc explanation or surrogate model.

## Features

| Capability | What it enables |
| --- | --- |
| Automated rule discovery | Bootstrap-based generation, deduplication, and selection of explicit decision rules. |
| Interpretable model structure | Inspect rule IDs, feature conditions, support, target estimates, and selection-time constraint results. |
| Individual prediction audits | Identify exactly which rules fired, their estimates or votes, and the aggregation used to reach the decision. |
| Multiple prediction modes | Soft probability aggregation, majority voting, or a binary ANY/OR rule policy. Numeric regression uses aggregated rule means. |
| Constrained rule learning | Require individual candidates or the proposed ensemble to meet precision, support, false-positive rate, or other thresholds. |
| Secondary objectives | Discover rules using the primary target `y` while gating acceptance on a numeric business outcome `y2`, such as loss exposure or handling cost. Multiple constraints and custom metric callbacks are supported. |
| Updatable rule statistics | Refresh class counts, regression moments and histograms, and secondary outcome summaries on fresh labeled data. Optional decay reduces the influence of older observations. |
| Incremental rule discovery | Use `partial_fit` to recalibrate existing rules and optionally search for new ones. |
| Rule and condition pruning | Remove entire rules or simplify rule predicates when selection performance and applicable constraints permit. |
| Model-level audit history | Inspect versioned rule lifecycle and update events; optionally log rejected candidates and their constraint failures. |
| Probability calibration | Temperature scaling on separate labeled data for probability mode. |
| sklearn-style interface | Familiar `fit`, `predict`, `predict_proba`, `partial_fit`, `get_params`, and `score` methods. |
| Accelerated inference | NumPy by default, optional Numba CPU acceleration, experimental CuPy inference. Discovery and selection remain CPU-based. |

### Prediction modes

| Mode | Decision logic | Typical use |
| --- | --- | --- |
| `probability` (classifier default) | Aggregate the empirical class-probability estimates of matching rules and a weighted global prior. | Risk estimation and ranking |
| `vote` | Each matching rule contributes one vote for its dominant class; the most votes wins. | Consensus classification |
| `any` | Predict the configured positive class if **any** accepted rule fires; otherwise predict negative. | Compact binary rule policies |
| Regression | Aggregate the empirical target means of matching rules and a weighted global prior. | Continuous outcome prediction |

Voting ties are resolved using probability aggregation, then the global prior, then deterministic class order. When no rules match, probability/vote/regression modes fall back to the global prior or mean; ANY mode explicitly returns the negative class. Vote fractions and ANY's hard 0/1 outputs are not calibrated event probabilities.

## Installation

Python 3.10 or newer. From the root of this repository:

```bash
python -m pip install .
```

For development and examples, use an editable installation:

```bash
python -m pip install -e ".[dev,notebooks]"
```

Optional acceleration: `python -m pip install ".[numba]"`.
For CuPy, install the CUDA-compatible CuPy distribution for your own environment
separately; CUDA inference is experimental and training remains CPU-only.

After a successful release to PyPI, the intended installation command is
`python -m pip install twig-ensemble`. The distribution name is proposed;
availability and ownership must be confirmed before publishing. The Python
import name is `twig_ensemble`.

## Quick start

The examples below use held-out test data to report predictive performance. They also report rule count, which is a useful measure of the complexity of the learned rule engine. The three training datasets are independent; the audit and probability example reuse the Iris split.

### 1. Multiclass classification — voting

Train on the Iris dataset, then inspect performance and the learned rules.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from twig_ensemble import TwigEnsembleClassifier

X, y = load_iris(return_X_y=True, as_frame=True)
iris_X_train, iris_X_test, iris_y_train, iris_y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

iris_model = TwigEnsembleClassifier(
    prediction_mode="vote",
    max_iter=65,
    max_rules=80,
    random_state=42,
)
iris_model.fit(iris_X_train, iris_y_train)
iris_pred = iris_model.predict(iris_X_test)
iris_votes = iris_model.predict_proba(iris_X_test)
iris_rules = iris_model.get_model_rules()

print(f"Rules:             {len(iris_rules)}")
print(f"Accuracy:          {accuracy_score(iris_y_test, iris_pred):.4f}")
print(f"Balanced accuracy: {balanced_accuracy_score(iris_y_test, iris_pred):.4f}")
print(f"Macro F1:          {f1_score(iris_y_test, iris_pred, average='macro'):.4f}")

print(iris_rules[["rule_id", "logic", "n_matched", "dominant_class"]].to_string(index=False))
```

**Example output** (fixed seed):

```text
Rules:             5
Accuracy:          0.8421
Balanced accuracy: 0.8462
Macro F1:          0.8424
rule_id                                                            logic  n_matched  dominant_class
R000000  petal width (cm) > 0.46681659 AND petal width (cm) <= 1.4277527        6.0               1
R000001                                     petal width (cm) > 1.4277527        9.0               2
R000002                                        petal length (cm) <= 2.65        8.0               0
R000003             sepal length (cm) > 5.45 AND petal width (cm) <= 1.7        6.0               1
R000004 sepal length (cm) > 5.8038598 AND petal length (cm) <= 5.3838791        5.0               1
```

For per-class metrics, use sklearn's `classification_report(iris_y_test, iris_pred)`.

**Alternative: soft probability aggregation**

Fit the same training split in probability mode rather than switching the aggregation of an already fitted voting model:

```python
from sklearn.metrics import log_loss

prob_model = TwigEnsembleClassifier(
    prediction_mode="probability",
    max_iter=65, max_rules=80, random_state=42,
)
prob_model.fit(iris_X_train, iris_y_train)
prob_pred = prob_model.predict(iris_X_test)
prob_scores = prob_model.predict_proba(iris_X_test)

print(f"Rules:    {len(prob_model.get_model_rules())}")
print(f"Accuracy: {accuracy_score(iris_y_test, prob_pred):.4f}")
print(f"Log loss: {log_loss(iris_y_test, prob_scores, labels=prob_model.classes_):.4f}")
```

Example output:

```text
Rules:    59
Accuracy: 0.9211
Log loss: 0.4558
```

The selection objective changes with the prediction mode (balanced accuracy for voting, log loss for probability, F1 for ANY by default). This illustrates a trade-off: the voting model selected five rules, while probability aggregation selected more rules and achieved higher accuracy on this split. Probability estimates can still benefit from calibration on a new, independent dataset.

### 2. Audit an individual prediction

Continue from the Iris example. Pass one observation as a one-row DataFrame to retain its feature names. The first return value from `predict_with_audit` is a score matrix for classification (vote fractions in this example); the actual selected label is in `predicted_class`.

```python
# Inspect one held-out record, rather than a dataset-level explanation.
row = iris_X_test.iloc[[1]]
scores, audit = iris_model.predict_with_audit(row)
decision = audit[0]

print("Input:", row.iloc[0].to_dict())
print("Predicted class:", decision["predicted_class"])
print("Actual class:", int(iris_y_test.iloc[1]))
print("Vote fractions:", scores[0].round(4).tolist())
print("Class order:", iris_model.classes_.tolist())
print("Model version:", decision["model_version"])
print("Aggregation:", decision["aggregation"])
print("Triggered rules:", len(decision["triggered_rules"]))

for rule in decision["triggered_rules"]:
    print(f'  {rule["rule_id"]}: {rule["logic"]}')
    print(f'    vote={rule["vote"]}, effective support={rule["effective_support"]:.0f}')
```

**Example audit output:**

```text
Input: {'sepal length (cm)': 6.3, 'sepal width (cm)': 3.3, 'petal length (cm)': 4.7, 'petal width (cm)': 1.6}
Predicted class: 1
Actual class: 1
Vote fractions: [0.0, 0.6667, 0.3333]
Class order: [0, 1, 2]
Model version: 0
Aggregation: hard vote fractions; ties use soft probabilities then prior
Triggered rules: 3
  R000001: petal width (cm) > 1.4277527
    vote=2, effective support=9
  R000003: sepal length (cm) > 5.45 AND petal width (cm) <= 1.7
    vote=1, effective support=6
  R000004: sepal length (cm) > 5.8038598 AND petal length (cm) <= 5.3838791
    vote=1, effective support=5
```

Two rules vote for class 1 (versicolor) and one votes for class 2 (virginica), so the model predicts class 1. The audit also includes the baseline, each matching rule's class estimates (`estimate`), and its support rate. The complete record is a Python dictionary that can be retained with a transaction or written into a decision log. Classification also offers `predict(row, return_audit_trail=True)` when the label itself is the desired return value.

Rule conditions in the readable output are formatted for display; the structured `conditions` column in `get_model_rules()` retains thresholds at inference precision. For a long-lived decision log, save the audit with the corresponding model artifact/version and input context in your own system; the in-memory model history is not an immutable external log.

### 3. Binary ANY / OR classification — generate a constrained rule engine

In ANY mode, the model is a simple collection of positive-triggering rules:

- If at least one rule matches, predict the positive class.
- If no rules match, predict negative.

The following synthetic example has a known two-region target, as well as a fictional monetary exposure `loss` that is **not** a prediction feature. We want high-precision rules, adequate support, a low false-positive rate, and no decrease in the fraction of positive-event value captured when a rule is added or replaced.

```python
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from twig_ensemble import TwigEnsembleClassifier, RuleConstraint

rng = np.random.default_rng(42)
X = pd.DataFrame(rng.normal(size=(1000, 4)),
                 columns=["signal_a", "signal_b", "noise_a", "noise_b"])
y = ((X["signal_a"] > 1.2) | (X["signal_b"] < -1.5)).astype(int)
loss = 10 + 100 * y.to_numpy() + rng.uniform(0, 10, len(y))

any_X_train, any_X_test = X.iloc[:800], X.iloc[800:]
any_y_train, any_y_test = y.iloc[:800], y.iloc[800:]
loss_train, loss_test = loss[:800], loss[800:]

any_model = TwigEnsembleClassifier(
    prediction_mode="any",
    positive_class=1,
    selection_metric="f1",
    max_rules=20,
    max_iter=75,
    log_rejections=True,
    random_state=42,
    constraints=[
        RuleConstraint("precision", scope="rule", metric="precision",
                       positive_class=1, threshold=0.8),
        RuleConstraint("support", scope="rule", metric="support", threshold=8),
        RuleConstraint("fpr_cap", scope="ensemble", metric="false_positive_rate",
                       positive_class=1, operator="<=", threshold=0.10),
        RuleConstraint("capture", scope="ensemble", target="y2",
                       metric="captured_positive_value_rate", positive_class=1,
                       direction="maximize", min_delta=0),
    ],
)
any_model.fit(any_X_train, any_y_train, y2=loss_train)
any_pred = any_model.predict(any_X_test)
any_rules = any_model.get_model_rules()

tn, fp, fn, tp = confusion_matrix(any_y_test, any_pred, labels=[0, 1]).ravel()
positive = any_y_test.to_numpy() == 1
value_capture = loss_test[positive & (any_pred == 1)].sum() / max(loss_test[positive].sum(), 1e-12)

print(f"Rules:            {len(any_rules)}")
print(f"Precision:        {precision_score(any_y_test, any_pred, zero_division=0):.4f}")
print(f"Recall:           {recall_score(any_y_test, any_pred, zero_division=0):.4f}")
print(f"F1:               {f1_score(any_y_test, any_pred, zero_division=0):.4f}")
print(f"False-positive rate: {fp / max(tn + fp, 1):.4f}")
print(f"Review rate:      {(any_pred == 1).mean():.2%}")
print(f"Value capture:    {value_capture:.2%}")
print(any_rules[["rule_id", "logic", "n_matched", "any_positive_lift"]].to_string(index=False))
```

**Example output:**

```text
Rules:            2
Precision:        0.9032
Recall:           1.0000
F1:               0.9492
False-positive rate: 0.0174
Review rate:      15.50%
Value capture:    100.00%
rule_id                  logic  n_matched  any_positive_lift
R000000 signal_b <= -1.5159506       12.0           4.477124
R000001   signal_a > 1.1897487       17.0           4.806397
```

The learned rule set itself can be reviewed as a policy. Unlike a tree requiring traversal, independent accepted ANY rules form an OR of rule conditions. Actual decisions depend on the union of their matches; overlapping rules do not double-count selected transactions.

Inspect the acceptance evidence as well as the rule predicates:

```python
print(any_model.constraint_rejections_)
for rule in any_model.get_model_rules().to_dict("records"):
    print(rule["rule_id"], rule["acceptance_metrics"])
```

With rejection logging enabled, `any_model.events_` also includes a bounded history of rejected candidates. You can supply a custom Python callable as a `RuleConstraint` metric, or provide external selection data via `fit(..., X_eval=X_selection, y_eval=y_selection, y2_eval=loss_selection)` rather than using Twig's internal selection split.

All configured constraints must pass in addition to improvement in the primary selection objective. In this example the precision threshold applies to **each rule** and the false-positive-rate cap applies to the **proposed ensemble**, on internal selection data. The gates are not guarantees of future or test-set performance. Value capture measures observed synthetic positive-event exposure selected, not causal prevented loss.

### 4. Regression

Twig's regressor stores empirical target statistics for its rules, rather than treating the rules as fixed predictions.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from twig_ensemble import TwigEnsembleRegressor

X, y = load_diabetes(return_X_y=True, as_frame=True)
reg_X_train, reg_X_test, reg_y_train, reg_y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

reg_model = TwigEnsembleRegressor(max_iter=60, random_state=42)
reg_model.fit(reg_X_train, reg_y_train)
reg_pred = reg_model.predict(reg_X_test)
reg_rules = reg_model.get_model_rules()

print(f"Rules: {len(reg_rules)}")
print(f"R²:    {r2_score(reg_y_test, reg_pred):.4f}")
print(f"MAE:   {mean_absolute_error(reg_y_test, reg_pred):.4f}")
print(f"RMSE:  {np.sqrt(mean_squared_error(reg_y_test, reg_pred)):.4f}")
print(reg_rules[["rule_id", "logic", "n_matched", "mean", "variance"]].head().to_string(index=False))
```

**Example output (summary):**

```text
Rules: 70
R²:    0.4353
MAE:   47.8615
RMSE:  55.8792
```

The regressor supports the same rule-statistics updates, secondary numeric outcome constraints, pruning and per-record audit capability.

## Update and maintain a learned rule engine

### Recalibrate and discover

Rather than rebuilding the entire model every time labeled information arrives, update the existing rule statistics. The following API examples assume **fresh, separately collected** observations, not any of the untouched test sets above. Here `model` represents an already-fitted estimator without secondary-outcome gates.

```python
# Update existing rule statistics without changing the rule predicates.
model.partial_fit(X_new, y_new, discover=False)

# Alternatively, on a DIFFERENT fresh labeled batch:
model.partial_fit(X_later, y_later, discover=True)
```

For models trained with secondary-outcome constraints, provide the aligned `y2` when available; secondary discovery gates require it. For example:

```python
# On a new batch of labeled transactions:
any_model.partial_fit(X_new, y_new, y2=loss_new, discover=True)
```

`calibrate(X_new, y_new, decay=0.95)` is an alternative statistics-only update with optional decay; don't call both update methods on the same batch. Decay weights down previously accumulated statistics rather than removing individual observations.

For probability-mode classifiers, `calibrate_probabilities(X_calibration, y_calibration)` separately fits a temperature on independent labeled data. This adjusts the confidence estimates without changing the rule predicates; online rule updates invalidate that temperature calibration.

### Prune rules and predicates

Twig supports two kinds of pruning:

- `prune_weak_rules` removes entire rules when the selection objective and applicable ensemble constraints permit it.
- `prune_rules` simplifies individual rules by greedily removing conditions. It recalculates statistics for each modified rule on a separate calibration dataset before evaluating the candidate on the selection dataset.

The following **self-contained Iris example** explicitly defines all four datasets. It trains a separate model so the earlier Quick Start models remain unchanged for the benchmarks.

| Dataset | Purpose |
| --- | --- |
| Training | Discover and fit the initial rules. |
| Pruning calibration | Re-estimate target statistics when a rule's conditions change. |
| Pruning selection | Decide whether to accept a rule removal or simplification. |
| Test | Evaluate the model before and after pruning without using these results to select rules. |

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from twig_ensemble import TwigEnsembleClassifier

X, y = load_iris(return_X_y=True, as_frame=True)

# Reserve an untouched test dataset.
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# Reserve separate labeled observations for pruning.
X_train, X_prune, y_train, y_prune = train_test_split(
    X_dev, y_dev, test_size=0.30, stratify=y_dev, random_state=42
)

# Separate rule-statistics recalibration from rule selection.
X_calibration, X_selection, y_calibration, y_selection = train_test_split(
    X_prune, y_prune, test_size=0.50, stratify=y_prune, random_state=42
)

pruning_model = TwigEnsembleClassifier(
    prediction_mode="vote",
    max_iter=100,
    max_rules=80,
    random_state=42,
)
pruning_model.fit(X_train, y_train)

rules_before = pruning_model.get_model_rules()
accuracy_before = accuracy_score(y_test, pruning_model.predict(X_test))

# Retire whole rules if removal satisfies the objective and applicable gates.
dropped = pruning_model.prune_weak_rules(X_selection, y_selection)

# Simplify individual predicates, re-estimating each modified rule.
changes = pruning_model.prune_rules(
    X_calibration, y_calibration, X_selection, y_selection
)

rules_after = pruning_model.get_model_rules()
accuracy_after = accuracy_score(y_test, pruning_model.predict(X_test))

conditions_before = int(rules_before["n_conditions"].sum()) if len(rules_before) else 0
conditions_after = int(rules_after["n_conditions"].sum()) if len(rules_after) else 0

print(f"Rules before:       {len(rules_before)}")
print(f"Rules after:        {len(rules_after)}")
print(f"Rules removed:      {len(dropped)}")
print(f"Predicates pruned:  {len(changes)}")
print(f"Conditions before:  {conditions_before}")
print(f"Conditions after:   {conditions_after}")
print(f"Accuracy before:    {accuracy_before:.4f}")
print(f"Accuracy after:     {accuracy_after:.4f}")
print("Dropped rule IDs:", dropped)
print("Predicate changes:")
print(changes.to_string(index=False) if not changes.empty else "None accepted")
```

**Example output** (fixed seed):

```text
Rules before:       8
Rules after:        3
Rules removed:      5
Predicates pruned:  0
Conditions before:  12
Conditions after:   4
Accuracy before:    0.9211
Accuracy after:     0.9211
Dropped rule IDs: ['R000004', 'R000006', 'R000005', 'R000001', 'R000002']
Predicate changes:
None accepted
```

In this small example, whole-rule pruning reduces the ensemble while retaining the same held-out accuracy; no condition-level changes were accepted afterward. These methods are greedy and do not guarantee that any particular rule or predicate can be removed. A larger dataset generally provides more reliable calibration and selection evidence. The selection objective and constraints are evaluated on the selection set; they do not guarantee unchanged test performance.

For a **model with secondary-outcome constraints**, split the aligned secondary outcome along with the features and primary labels. Supply the actual secondary outcomes for the pruning subsets via `y2_eval=loss_selection` and, for predicate pruning, `y2_cal=loss_calibration`. These loss arrays are not needed for the Iris example.

For an already-fitted model, use newly collected labeled observations for these pruning subsets instead of retraining. Never substitute the final test set for selection or calibration data. Inspect `model.get_model_rules()`, `model.events_`, and (for configured constraints) `model.constraint_rejections_` when reviewing changes. Existing rules are not automatically reapproved after drift; in ANY mode previously learned rules remain positive triggers until the rule set is explicitly changed.

## Illustrative benchmarks

Twig is intended to balance predictive performance with explicit, independently inspectable decision rules, not to beat every black-box estimator on predictive accuracy alone.

The following comparisons use the **same held-out splits** and Twig configurations as the Quick Start examples: 38 Iris, 200 synthetic binary, and 111 diabetes test observations. Baselines are standard scikit-learn estimators fitted on the same training rows. No model is tuned against the test splits.

### Iris — multiclass classification

Higher accuracy and macro F1 are better.

| Model | Twig rules | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Twig (vote) | 5 | 0.8421 | 0.8424 |
| Twig (probability) | 59 | 0.9211 | 0.9230 |
| Decision tree | — | 0.8947 | 0.8968 |
| Random forest (100 trees) | — | 0.9211 | 0.9230 |
| Histogram gradient boosting | — | 0.8947 | 0.8968 |

### Synthetic binary target — constrained rule discovery

Higher precision, recall, F1 and value capture are better; lower false-positive rate (FPR) is better.

| Model | Twig rules | Precision | Recall | F1 | FPR | Value capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Twig (ANY, constrained) | 2 | 0.9032 | 1.0000 | 0.9492 | 0.0174 | 100.00% |
| Decision tree | — | 0.9333 | 1.0000 | 0.9655 | 0.0116 | 100.00% |
| Random forest (100 trees) | — | 0.9655 | 1.0000 | 0.9825 | 0.0058 | 100.00% |
| Histogram gradient boosting | — | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 100.00% |

### Diabetes — regression

Higher R² is better; lower mean absolute error (MAE) and root mean squared error (RMSE) are better.

| Model | Twig rules | R² | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Twig (regressor) | 70 | 0.4353 | 47.8615 | 55.8792 |
| Decision tree | — | -0.0745 | 58.8378 | 77.0824 |
| Random forest (100 trees) | — | 0.4556 | 43.7364 | 54.8645 |
| Histogram gradient boosting | — | 0.3928 | 45.7973 | 57.9430 |

**What these runs illustrate:** probability-mode Twig matched random forest on Iris accuracy and macro F1. ANY mode recovered a compact two-rule policy with full test-set recall and observed value capture, although the baselines achieved higher precision. The regression ensemble was competitive with the tree-based baselines, but the random forest had the best R² and MAE in this particular comparison. These results illustrate the trade-off between accuracy and explicit rule structure; they do not establish general superiority.

These are fixed-seed illustrative results from Twig Ensemble 2.2.0, Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5 and pandas 2.2.3, using the default NumPy backend. They are not cross-validated estimates, a controlled speed benchmark, or evidence of production fraud/credit performance. The binary example is deliberately constructed from two simple target regions and naturally favors rule-based learners.

Twig internally reserves discovery, calibration, and selection subsets from the training portion; the sklearn baselines fit the entire training portion. Only the constrained Twig ANY model explicitly uses the secondary outcome and the gates above; the baselines are compared on their resulting decisions without those acceptance constraints. Rule counts refer to Twig's explicit rules; counting forest trees or leaves is not directly equivalent. Results can vary by package version and split.

<details>
<summary>Reproduce the benchmark comparisons</summary>

Run the Quick Start training examples above (including the probability alternative) in the same Python session, then run:

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, r2_score, mean_absolute_error, mean_squared_error,
)
import numpy as np
import pandas as pd

def classifier_baselines():
    return {
        "Decision tree": DecisionTreeClassifier(random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
        "Histogram gradient boosting": HistGradientBoostingClassifier(random_state=42),
    }

def regression_baselines():
    return {
        "Decision tree": DecisionTreeRegressor(random_state=42),
        "Random forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
        "Histogram gradient boosting": HistGradientBoostingRegressor(random_state=42),
    }

def compare(models, X_train, y_train, X_test, y_test, metrics):
    rows = []
    for name, estimator in models.items():
        # Reuse the already-fitted Twig model (including its optional y2 gates).
        if not name.startswith("Twig"):
            estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        n_rules = len(estimator.get_model_rules()) if name.startswith("Twig") else "-"
        rows.append({"Model": name, "Twig rules": n_rules, **metrics(y_test, pred)})
    return pd.DataFrame(rows)

def multiclass_metrics(y, pred):
    return {"Accuracy": accuracy_score(y, pred),
            "Macro F1": f1_score(y, pred, average="macro")}

def binary_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    positive = np.asarray(y) == 1
    capture = loss_test[positive & (pred == 1)].sum() / max(loss_test[positive].sum(), 1e-12)
    return {"Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "FPR": fp / max(tn + fp, 1), "Value capture": capture}

def regression_metrics(y, pred):
    return {"R2": r2_score(y, pred),
            "MAE": mean_absolute_error(y, pred),
            "RMSE": np.sqrt(mean_squared_error(y, pred))}

iris_results = compare(
    {"Twig (vote)": iris_model, "Twig (probability)": prob_model, **classifier_baselines()},
    iris_X_train, iris_y_train, iris_X_test, iris_y_test, multiclass_metrics,
)
any_results = compare(
    {"Twig (ANY, constrained)": any_model, **classifier_baselines()},
    any_X_train, any_y_train, any_X_test, any_y_test, binary_metrics,
)
reg_results = compare(
    {"Twig (regressor)": reg_model, **regression_baselines()},
    reg_X_train, reg_y_train, reg_X_test, reg_y_test, regression_metrics,
)

for results in (iris_results, any_results, reg_results):
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
```

</details>

## Examples and documentation

| Resource | Description |
| --- | --- |
| [Quick start script](examples/quick_start.py) | Runnable classification, constraints, regression and ANY examples |
| [Fraud operations lab](notebooks/3_Synthetic_Fraud_Operations_Hands_On.ipynb) | End-to-end simulated fraud workflow, secondary loss, audits, updates and pruning |
| [V2.2 experiments](notebooks/2_Twig_Ensemble_v2_Voting_Constraints_ANY.ipynb) | Voting, ANY rules and constraints, including multiclass and regression |
| [Usage guide](docs/usage.md) | Detailed prediction, constraint, calibration, pruning and update API |
| [Release guide](docs/releasing.md) | Repository migration, package builds and PyPI release steps |
| [Changelog](CHANGELOG.md) | Version history |

Run `python examples/quick_start.py` or, after installing the notebook extra,
`jupyter lab notebooks`. Both active notebooks use offline built-in or
synthetically generated data. The optional CSV in `data/` is synthetic.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m build
python -m twine check dist/*
```

Add `numba` to the extras for optional backend-parity tests. The CI workflow
tests supported Python versions and checks the built wheel.

## Limitations

Twig is a research prototype, not a validated automated credit, fraud, or
other consequential decision system. Greedy rule selection may overfit the
selection set; use separate untouched out-of-time tests. Rule constraints are
evaluated during candidate selection, not guaranteed to hold after data drift.
Greedy selection is not guaranteed to find a globally optimal or minimum-size rule set.
The classifier supports multiclass, not multilabel; it accepts finite numeric
features and a single numeric auxiliary target. GPU training, distributed
training and out-of-core processing are not implemented. CUDA inference has
not been validated on hardware in the supplied experiments.

Models serialized with earlier code are not guaranteed compatible; keep an
original environment or retrain when migrating. Never load untrusted pickles.
Legacy source is retained separately and is not installed by the new package.

## License

[Apache License 2.0](LICENSE), retained from the original repository.
