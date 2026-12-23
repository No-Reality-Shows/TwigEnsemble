"""Minimal runnable examples for Twig Ensemble v2.2. Install the package first."""
from sklearn.datasets import load_iris, make_regression
from sklearn.model_selection import train_test_split
from twig_ensemble import TwigEnsembleClassifier, TwigEnsembleRegressor, RuleConstraint
import numpy as np

# Multiclass voting
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.25, stratify=y, random_state=42)
voter = TwigEnsembleClassifier(prediction_mode="vote", random_state=42, max_iter=65)
voter.fit(X_train, y_train)
print("Iris voting rules:", len(voter.rules_))
print("Iris vote fractions:\n", voter.predict_proba(X_test[:8]))
print("Iris chosen classes:", voter.predict(X_test[:8]))

# Classification constraints on the primary y and a simulated secondary value.
rng = np.random.default_rng(42)
y_bin = (y == 2).astype(int)
loss = 20 + 100 * y_bin + rng.uniform(0, 10, len(y))
policies = [
    RuleConstraint("precision", "rule", "precision", positive_class=1, threshold=.70),
    RuleConstraint("loss", "rule", "mean", target="y2", threshold=25),
    RuleConstraint("capture", "ensemble", "captured_positive_value_rate",
                   target="y2", positive_class=1, min_delta=0),
]
clf = TwigEnsembleClassifier(max_iter=40, constraints=policies, random_state=42)
clf.fit(X, y_bin, y2=loss)
print("Constrained classification rules:", len(clf.rules_))
print("Constraint rejection counts:", clf.constraint_rejections_)

# Regression uses the same constraints interface (without categorical voting).
Xr, yr = make_regression(n_samples=200, n_features=5, random_state=42)
margin = np.maximum(0, 40 + Xr[:, 0] * 20)
reg = TwigEnsembleRegressor(max_iter=25, random_state=42, constraints=[
    RuleConstraint("margin", "rule", "mean", target="y2", threshold=30),
])
reg.fit(Xr, yr, y2=margin)
print("Regression predictions:", reg.predict(Xr[:3]))

# NEW v2.2: ANY / OR binary classification. A match to ANY accepted rule
# predicts positive; no matches predict negative. The estimator chooses new
# rules by improvement in the OR-based F1 objective by default.
from sklearn.metrics import f1_score, precision_score, recall_score
rng = np.random.default_rng(16)
X_any = rng.normal(size=(900, 5))
y_any = ((X_any[:, 0] > 1.2) | (X_any[:, 1] < -1.5)).astype(int)
value_any = 10 + 100 * y_any + rng.random(len(y_any)) * 10
X_dev, X_hold, y_dev, y_hold, v_dev, v_hold = train_test_split(
    X_any, y_any, value_any, test_size=.2, stratify=y_any, random_state=16)
any_model = TwigEnsembleClassifier(
    prediction_mode="any", positive_class=1, max_iter=75, max_rules=12,
    max_batch_features=.8, random_state=16,
    constraints=[
        RuleConstraint("precision", "rule", "precision", threshold=.8),
        RuleConstraint("support", "rule", "support", threshold=8),
        RuleConstraint("fpr", "ensemble", "false_positive_rate",
                       operator="<=", threshold=.15),
        RuleConstraint("capture", "ensemble", "captured_positive_value_rate",
                       target="y2", direction="maximize", min_delta=0),
    ])
any_model.fit(X_dev, y_dev, y2=v_dev)
any_preds = any_model.predict(X_hold)
print("ANY accepted rules:", len(any_model.rules_))
print("ANY F1 / precision / recall:", f1_score(y_hold, any_preds),
      precision_score(y_hold, any_preds, zero_division=0), recall_score(y_hold, any_preds))
print(any_model.get_model_rules()[["rule_id", "logic", "any_positive_lift"]].head(12))
# Returned predict_proba() values in ANY mode are one-hot 0/1 decision indicators.
print("ANY hard outputs:", any_model.predict_proba(X_hold[:3]))
print("ANY audit:", any_model.predict_with_audit(X_hold[:1])[1][0])
