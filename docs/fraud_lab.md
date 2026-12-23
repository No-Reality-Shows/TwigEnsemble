# Twig Ensemble v2.2 — Fraud Operations Hands-On Lab

An **executed**, self-contained Jupyter notebook with the unchanged v2.2 engine. All results come from simulated data—not a real fraud benchmark.

## Quick start

From the repository root install the notebook dependencies with
`python -m pip install -e ".[notebooks]"`. Open
[the fraud notebook](../notebooks/Twig_Fraud_Operations_Hands_On.ipynb)
in JupyterLab (`jupyter lab notebooks`) or VS Code. Use the same Python
environment as the kernel and run all cells. The optional [CSV](../data/)
is an export for manual exploration; the notebook generates its own data.

## Explore these capabilities

1. `probability`, `vote`, and binary `any` inference and rule selection.
2. Compact rule discovery and marginal true-positive/false-positive coverage.
3. Five simultaneous hard rule/ensemble constraints, including secondary `y2`.
4. A custom Python utility callback as an optional sixth constraint.
5. Rejection reasons, accepted-rule statistics, `predict_with_audit()`, and per-feature rule frequency.
6. `partial_fit(discover=False)` versus `partial_fit(discover=True)` after synthetic fraud-pattern drift.
7. Whole-rule retirement and condition-level pruning using separate pruning data.
8. External probability threshold selection and optional probability temperature calibration.
9. Regressor fitting using a separate operational review-time target and cost outcome.

## Working with your own data

`X` must be a 2-D finite numeric array or pandas DataFrame with the same feature order on all calls. `y` is a binary target for ANY mode (`positive_class=1` by default, configurable). The optional `y2` is a **single numeric one-dimensional array** aligned row-for-row with `X` and `y`; supply `y2_eval` when using external validation and a gate targets `y2`. Do **not** include post-decision variables, losses, or labels in the predictors.

For event streams, keep update batches fresh: a repeated `partial_fit`/`calibrate` counts observations again. `partial_fit(discover=False)` preserves rule logic; `discover=True` can add/replace rules. Keep a separate out-of-time test period and do not use it to optimize constraints, thresholds, or pruning.

## Interpretation cautions

- Fraud patterns, outcomes, and synthetic losses were generated solely to exercise the code. `captured_positive_value_rate` indicates observed positives covered, **not loss prevented**.
- ANY outputs a hard OR policy, **not calibrated probabilities**. Voting shares are also not guaranteed calibrated. Probability mode may require an operational decision threshold distinct from 0.5 on highly imbalanced data.
- For real fraud, outcomes may be censored by approvals/declines and require careful experimental or causal interpretation.
- Rule selection repeatedly optimizes against a development set and can overfit; greedy discovery is not guaranteed to yield the smallest rule set.
- Do not deploy this research prototype directly in fraud, credit, lending, or similarly consequential decisions without independent validation, fairness checks, governance, and human oversight.
