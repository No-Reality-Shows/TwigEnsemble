# Twig Ensemble

An auditable, updatable ensemble of decision-tree rules for classification and
regression. Twig learns rules from historical data, evaluates candidates against
a primary objective and optional operational constraints, and exposes the rules
that contributed to each prediction.

Rather than maintaining a forest of opaque estimators, Twig extracts tree paths
from bootstrapped samples and stores the selected paths as explicit rules with
empirical target statistics. These statistics can be refreshed as new observations arrive.

**Version 2.2.0 · Research prototype · Apache 2.0**

## Features

- Binary and mutually exclusive multiclass classification; numeric regression.
- Soft probability aggregation, majority voting, and binary ANY (OR) decisions.
- Independent rule and ensemble constraints, including a numeric secondary outcome (`y2`).
- Incremental rule-statistics updates, optional new rule discovery and pruning.
- Human-readable rule tables and per-record prediction audits.
- NumPy CPU backend, optional Numba acceleration and experimental CuPy inference.
- sklearn-style estimator API (`fit`, `predict`, `predict_proba`, `partial_fit`, `get_params`).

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

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from twig_ensemble import TwigEnsembleClassifier

X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = TwigEnsembleClassifier(
    prediction_mode="vote",
    max_iter=65, max_rules=80, random_state=42,
)
model.fit(X_train, y_train)

labels = model.predict(X_test)
votes = model.predict_proba(X_test)
rules = model.get_model_rules()
_, audit = model.predict_with_audit(X_test.iloc[:3])
print(rules.head())
print(audit[0])
```

### Binary OR decisions with operational constraints

```python
import numpy as np
from twig_ensemble import TwigEnsembleClassifier, RuleConstraint

rng = np.random.default_rng(42)
X = rng.normal(size=(1000, 4))
y = ((X[:, 0] > 1.2) | (X[:, 1] < -1.5)).astype(int)
loss = 10 + 100 * y + rng.uniform(0, 10, len(y))

model = TwigEnsembleClassifier(
    prediction_mode="any", positive_class=1,
    max_rules=20, max_iter=75, random_state=42,
    constraints=[
        RuleConstraint("precision", scope="rule", metric="precision",
                       threshold=0.8),
        RuleConstraint("support", scope="rule", metric="support", threshold=8),
        RuleConstraint("capture", scope="ensemble", target="y2",
                       metric="captured_positive_value_rate",
                       direction="maximize", min_delta=0),
    ],
)
model.fit(X[:800], y[:800], y2=loss[:800])
decisions = model.predict(X[800:])
```

ANY mode predicts positive if any accepted rule triggers. Its `predict_proba`
outputs are hard indicators, not calibrated probabilities. Vote fractions are
also not calibrated probabilities. Use `prediction_mode="probability"` for
soft estimates and a separate calibration dataset when needed.

### Regression

```python
from sklearn.datasets import load_diabetes
from twig_ensemble import TwigEnsembleRegressor

X, y = load_diabetes(return_X_y=True)
model = TwigEnsembleRegressor(max_iter=60, random_state=42)
model.fit(X[:350], y[:350])
predictions = model.predict(X[350:])
```

For updates, use fresh labeled observations with
`model.partial_fit(X_new, y_new, discover=False)` to update statistics only,
or `discover=True` to search for new rules. If your constraints require
secondary outcomes, pass the aligned `y2` array as well. Do not count the same
batch twice.

## Examples and documentation

| Resource | Description |
| --- | --- |
| [Quick start script](examples/quick_start.py) | Runnable classification, constraints, regression and ANY examples |
| [Fraud operations lab](notebooks/Twig_Fraud_Operations_Hands_On.ipynb) | End-to-end simulated fraud workflow, secondary loss, audits, updates and pruning |
| [V2.2 experiments](notebooks/Twig_Ensemble_v2_2_Voting_Constraints_ANY.ipynb) | Voting, ANY rules and constraints, including multiclass and regression |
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
The classifier supports multiclass, not multilabel; it accepts finite numeric
features and a single numeric auxiliary target. GPU training, distributed
training and out-of-core processing are not implemented. CUDA inference has
not been validated on hardware in the supplied experiments.

Models serialized with earlier code are not guaranteed compatible; keep an
original environment or retrain when migrating. Never load untrusted pickles.
Legacy source is retained separately and is not installed by the new package.

## License

[Apache License 2.0](LICENSE), retained from the original repository.
