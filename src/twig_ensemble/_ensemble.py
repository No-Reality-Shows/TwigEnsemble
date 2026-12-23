"""Twig Ensemble v2: auditable, updatable ensembles of decision-tree path rules.

This implementation is a research prototype, not a validated credit/risk decision system.
Dependencies: numpy, pandas, scikit-learn, scipy; optional numba and cupy.
Original TwigEnsembleClassifier.py / TwigEnsembleRegressor.py are not modified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import beta as beta_dist
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, _tree
from sklearn.utils.validation import check_is_fitted

try:
    from joblib import Parallel, delayed
except ImportError:
    Parallel = None

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


# op 0: <=; op 1: >. Exact tree thresholds are retained (never rounded).
Condition = tuple[int, int, float]

# Optional fused CUDA inference: one thread per record, compiled rule table.
# This avoids one CUDA kernel launch per rule/condition. CUDA path is untested
# in the provided CPU-only environment and should be validated on target GPU.
_CUPY_KERNEL_SRC = r"""
extern "C" __global__
void twig_predict(const float* X, const long long n, const int d,
                  const long long* starts, const int* fs,
                  const signed char* ops, const double* thresholds,
                  const double* values, const int n_rules,
                  const double* baseline, const double prior_strength,
                  const int n_outputs, double* out) {
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    double den = prior_strength;
    for (int k = 0; k < n_outputs; ++k)
        out[i * n_outputs + k] = prior_strength * baseline[k];
    for (int r = 0; r < n_rules; ++r) {
        bool matched = true;
        for (long long j = starts[r]; j < starts[r + 1]; ++j) {
            double x = (double) X[i * d + fs[j]];
            if (ops[j] == 0) {
                if (!(x <= thresholds[j])) { matched = false; break; }
            } else {
                if (!(x > thresholds[j])) { matched = false; break; }
            }
        }
        if (matched) {
            den += 1.0;
            for (int k = 0; k < n_outputs; ++k)
                out[i * n_outputs + k] += values[r * n_outputs + k];
        }
    }
    for (int k = 0; k < n_outputs; ++k)
        out[i * n_outputs + k] = den > 0 ? out[i * n_outputs + k] / den : baseline[k];
}
"""
_CUPY_KERNEL = None


def _canonical(conditions: tuple[Condition, ...]) -> tuple[Condition, ...]:
    """Tighten repeated bounds and return a deterministic rule signature."""
    bounds = {}
    for f, op, t in conditions:
        lo, hi = bounds.get(int(f), (-np.inf, np.inf))
        if op == 1:
            lo = max(lo, float(t))
        else:
            hi = min(hi, float(t))
        bounds[int(f)] = (lo, hi)
    result = []
    for f, (lo, hi) in sorted(bounds.items()):
        if lo >= hi:
            return ()
        if np.isfinite(lo):
            result.append((f, 1, lo))
        if np.isfinite(hi):
            result.append((f, 0, hi))
    return tuple(result)


def _mask_numpy(X: np.ndarray, conditions: tuple[Condition, ...]) -> np.ndarray:
    result = np.ones(len(X), dtype=np.bool_)
    for f, op, threshold in conditions:
        if op == 0:
            result &= np.less_equal(X[:, f], np.float64(threshold))
        else:
            result &= np.greater(X[:, f], np.float64(threshold))
    return result


if HAS_NUMBA:
    @njit(cache=True)
    def _mask_numba(X, features, ops, thresholds):
        out = np.empty(X.shape[0], dtype=np.bool_)
        for i in range(X.shape[0]):
            matched = True
            for j in range(len(features)):
                x = X[i, features[j]]
                if ops[j] == 0:
                    if not (x <= thresholds[j]):
                        matched = False
                        break
                elif not (x > thresholds[j]):
                    matched = False
                    break
            out[i] = matched
        return out

    @njit(parallel=True, cache=True)
    def _predict_numba(X, starts, features, ops, thresholds, rule_values, weights,
                       prior, prior_strength):
        n = X.shape[0]
        n_outputs = rule_values.shape[1]
        out = np.empty((n, n_outputs), dtype=np.float64)
        for i in prange(n):
            denominator = prior_strength
            for k in range(n_outputs):
                out[i, k] = prior_strength * prior[k]
            for r in range(len(weights)):
                match = True
                for j in range(starts[r], starts[r + 1]):
                    x = X[i, features[j]]
                    if ops[j] == 0:
                        if not (x <= thresholds[j]):
                            match = False
                            break
                    elif not (x > thresholds[j]):
                        match = False
                        break
                if match:
                    w = weights[r]
                    denominator += w
                    for k in range(n_outputs):
                        out[i, k] += w * rule_values[r, k]
            for k in range(n_outputs):
                out[i, k] = out[i, k] / denominator if denominator > 0 else prior[k]
        return out


@dataclass(frozen=True)
class RuleConstraint:
    """A hard gate on a candidate rule or the resulting ensemble.

    `metric` may be a supported string or a callable ``metric(context) -> float``.
    A callable receives a dictionary with keys ``scope``, ``target``, ``y``,
    ``y2``, ``mask`` (candidate rule match mask for rule-level gates),
    ``predictions`` (n-by-K probabilities or n-by-1 regression predictions),
    ``predicted_labels``, ``positive_class``, ``decision_threshold``,
    ``classes`` and ``model``. It must return a finite scalar.

    Set `threshold` to check a hard bound, `min_delta` to require ensemble
    metric improvement from the previous ensemble, or both. All constraints
    must pass (logical AND). `min_delta` applies only at ensemble scope.
    """
    name: str
    scope: str = "rule"     # 'rule' or 'ensemble'
    metric: object = "support"
    target: str = "y"       # 'y' or 'y2'
    operator: str = ">="   # '>=' or '<=' (for threshold)
    threshold: Optional[float] = None
    min_delta: Optional[float] = None
    direction: str = "maximize"  # for ensemble delta comparisons
    positive_class: object = None
    decision_threshold: Optional[float] = None


@dataclass
class TwigRule:
    rule_id: str
    conditions: tuple[Condition, ...]
    created_version: int
    last_gain: float = 0.0
    n_matched: float = 0.0
    n_seen: float = 0.0
    class_counts: Optional[np.ndarray] = None
    exposure_class_counts: Optional[np.ndarray] = None
    exposure_sum_y: float = 0.0
    exposure_sum_y2: float = 0.0
    sum_y: float = 0.0
    sum_y2: float = 0.0
    hist_counts: Optional[np.ndarray] = None
    secondary_n_seen: float = 0.0
    secondary_n_matched: float = 0.0
    secondary_sum: float = 0.0
    secondary_sum2: float = 0.0
    secondary_exposure_sum: float = 0.0
    acceptance_metrics: dict = field(default_factory=dict)
    candidate_id: Optional[str] = None

    def decay_stats(self, decay):
        self.n_matched *= decay
        self.n_seen *= decay
        self.sum_y *= decay
        self.sum_y2 *= decay
        self.exposure_sum_y *= decay
        self.exposure_sum_y2 *= decay
        if self.class_counts is not None:
            self.class_counts *= decay
        if self.exposure_class_counts is not None:
            self.exposure_class_counts *= decay
        if self.hist_counts is not None:
            self.hist_counts *= decay

    def decay_secondary(self, decay):
        self.secondary_n_seen *= decay
        self.secondary_n_matched *= decay
        self.secondary_sum *= decay
        self.secondary_sum2 *= decay
        self.secondary_exposure_sum *= decay


class _TwigBase(BaseEstimator):
    """Common public API for regression and classification rule ensembles.

    `max_iter` is the number of bootstrap trees attempted; `max_rules` caps the
    accepted *global* rules. Validation scores are selection scores, NOT
    unbiased test performance estimates.
    """
    def __init__(self, *, max_iter=120, n_iter_no_change=60, max_rules=200,
                 max_batch_size=1024, max_batch_features=0.5, max_depth=5,
                 min_support=5, prior_strength=1.0, smoothing=5.0,
                 validation_fraction=0.2, calibration_fraction=0.25,
                 min_improvement=1e-6, batch_trees=8, n_jobs=1,
                 max_validation_samples=5000, regression_bins=16,
                 decay=1.0, backend="numpy", inference_batch_size=25000,
                 random_state=None, verbose=0,
                 bootstrap_strategy="mixed", selection_weighting="uniform",
                 prediction_mode="probability", selection_metric="auto",
                 positive_class=None, any_min_positive_probability=None,
                 constraints=None, log_rejections=False,
                 max_rejection_events=500):
        self.max_iter = max_iter
        self.n_iter_no_change = n_iter_no_change
        self.max_rules = max_rules
        self.max_batch_size = max_batch_size
        self.max_batch_features = max_batch_features
        self.max_depth = max_depth
        self.min_support = min_support
        self.prior_strength = prior_strength
        self.smoothing = smoothing
        self.validation_fraction = validation_fraction
        self.calibration_fraction = calibration_fraction
        self.min_improvement = min_improvement
        self.batch_trees = batch_trees
        self.n_jobs = n_jobs
        self.max_validation_samples = max_validation_samples
        self.regression_bins = regression_bins
        self.decay = decay
        self.backend = backend
        self.inference_batch_size = inference_batch_size
        self.random_state = random_state
        self.verbose = verbose
        self.bootstrap_strategy = bootstrap_strategy
        self.selection_weighting = selection_weighting
        self.prediction_mode = prediction_mode
        self.selection_metric = selection_metric
        self.positive_class = positive_class
        self.any_min_positive_probability = any_min_positive_probability
        self.constraints = constraints
        self.log_rejections = log_rejections
        self.max_rejection_events = max_rejection_events

    @property
    def _is_classification(self):
        return isinstance(self, ClassifierMixin)

    def _validate_params(self):
        if self.max_iter < 0 or self.max_rules < 0 or self.batch_trees <= 0:
            raise ValueError("max_iter/max_rules must be nonnegative; batch_trees positive")
        if self.max_batch_size < 2 or self.max_depth < 1 or self.min_support < 1:
            raise ValueError("max_batch_size >= 2, max_depth >= 1, min_support >= 1 required")
        if not 0 < self.max_batch_features <= 1:
            raise ValueError("max_batch_features must be in (0, 1]")
        if not 0 < self.validation_fraction < 0.5 or not 0 < self.calibration_fraction < 0.8:
            raise ValueError("validation_fraction and calibration_fraction out of range")
        if self.prior_strength <= 0 or self.smoothing < 0:
            raise ValueError("prior_strength must be positive; smoothing nonnegative")
        if not 0 < self.decay <= 1:
            raise ValueError("decay must be in (0,1]")
        if self.backend not in ("numpy", "numba", "cupy"):
            raise ValueError("backend must be numpy, numba or cupy")
        if self.backend == "numba" and not HAS_NUMBA:
            raise ImportError("numba backend requested, but numba is not installed")
        if self.backend == "cupy":
            try:
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount() < 1:
                    raise RuntimeError("No CUDA device detected")
            except Exception as exc:
                raise ImportError("cupy backend requires a working CuPy CUDA installation") from exc
        if self.bootstrap_strategy not in ("uniform", "balanced", "mixed"):
            raise ValueError("bootstrap_strategy must be uniform, balanced, or mixed")
        if self.selection_weighting not in ("uniform", "balanced"):
            raise ValueError("selection_weighting must be uniform or balanced")
        if self.prediction_mode not in ("probability", "vote", "any"):
            raise ValueError("prediction_mode must be 'probability', 'vote', or 'any'")
        if self.prediction_mode != "probability" and not self._is_classification:
            raise ValueError("Regression does not support categorical voting or ANY; use prediction_mode='probability'")
        if (self.any_min_positive_probability is not None and
                not 0 <= self.any_min_positive_probability <= 1):
            raise ValueError("any_min_positive_probability must be None or in [0,1]")
        if self.selection_metric not in ("auto", "log_loss", "accuracy", "balanced_accuracy",
                                         "precision", "recall", "f1", "mse", "mae", "r2"):
            raise ValueError("Unsupported selection_metric")
        if self._is_classification and self.selection_metric in ("mse", "mae", "r2"):
            raise ValueError("Classification selection_metric must be log_loss/accuracy/balanced_accuracy")
        if not self._is_classification and self.selection_metric in ("log_loss", "accuracy", "balanced_accuracy", "precision", "recall", "f1"):
            raise ValueError("Regression selection_metric must be mse/mae/r2")
        if self.prediction_mode == "any" and self.selection_metric == "log_loss":
            raise ValueError("ANY predicts hard 0/1 outputs; use f1, precision, recall, accuracy, or balanced_accuracy, not log_loss")
        if self.max_rejection_events < 0:
            raise ValueError("max_rejection_events must be >= 0")
        self._constraints_ = self._normalize_constraints()
        if self.n_jobs != 1 and Parallel is None:
            raise ImportError("n_jobs != 1 requires joblib")
        if self.inference_batch_size <= 0:
            raise ValueError("inference_batch_size must be positive")
        if self.regression_bins < 1 or self.max_validation_samples < 10:
            raise ValueError("regression_bins >= 1, max_validation_samples >= 10 required")

    def _normalize_constraints(self):
        raw = [] if self.constraints is None else self.constraints
        if isinstance(raw, (dict, RuleConstraint)):
            raw = [raw]
        result, names = [], set()
        for i, entry in enumerate(raw):
            if isinstance(entry, RuleConstraint):
                c = entry
            elif isinstance(entry, dict):
                item = dict(entry)
                item.setdefault("name", f"constraint_{i}")
                c = RuleConstraint(**item)
            else:
                raise TypeError("constraints must contain RuleConstraint objects or dictionaries")
            if not c.name or c.name in names:
                raise ValueError("Constraint names must be nonempty and unique")
            names.add(c.name)
            if c.scope not in ("rule", "ensemble") or c.target not in ("y", "y2"):
                raise ValueError(f"Invalid scope or target in constraint {c.name!r}")
            if c.operator not in (">=", "<=") or c.direction not in ("maximize", "minimize"):
                raise ValueError(f"Invalid operator/direction in constraint {c.name!r}")
            if c.threshold is None and c.min_delta is None:
                raise ValueError(f"Constraint {c.name!r} needs threshold and/or min_delta")
            if c.min_delta is not None and (c.scope != "ensemble" or c.min_delta < 0):
                raise ValueError("min_delta requires scope='ensemble' and a nonnegative value")
            if c.decision_threshold is not None and not np.isfinite(c.decision_threshold):
                raise ValueError("decision_threshold must be finite")
            if c.threshold is not None and not np.isfinite(c.threshold):
                raise ValueError("threshold must be finite")
            result.append(c)
        return tuple(result)

    def _prepare_X(self, X, feature_names=None, fitted=False):
        if isinstance(X, pd.DataFrame):
            column_names = np.asarray([str(c) for c in X.columns])
            X_arr = X.to_numpy(dtype=np.float32)
        else:
            X_arr = np.asarray(X, dtype=np.float32)
            column_names = None
        if X_arr.ndim != 2 or X_arr.shape[1] == 0:
            raise ValueError("X must be a 2D numeric matrix with at least one feature")
        if not np.isfinite(X_arr).all():
            raise ValueError("X contains NaN or inf; impute/encode before using Twig v2")
        if feature_names is not None:
            names = np.asarray([str(c) for c in feature_names])
            if column_names is not None and not np.array_equal(column_names, names):
                raise ValueError("feature_names and DataFrame columns disagree")
        else:
            names = (column_names if column_names is not None else
                     self.feature_names_in_.copy() if fitted else np.asarray(
                         [f"X{i}" for i in range(X_arr.shape[1])]))
        if len(names) != X_arr.shape[1] or len(set(names)) != len(names):
            raise ValueError("Feature names must be unique and match X width")
        if fitted and (len(names) != self.n_features_in_ or
                       not np.array_equal(names, self.feature_names_in_)):
            raise ValueError("Feature names/order do not match the fitted model")
        return np.ascontiguousarray(X_arr), names

    def _prepare_y(self, y, n, fitted=False):
        y_arr = np.asarray(y).reshape(-1)
        if len(y_arr) != n:
            raise ValueError("X and y row counts differ")
        if self._is_classification:
            if fitted and not np.all(np.isin(y_arr, self.classes_)):
                raise ValueError("Unseen class in update; declare all classes on first partial_fit")
            return y_arr
        arr = np.asarray(y_arr, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Regression target must be finite")
        return arr

    @staticmethod
    def _prepare_y2(y2, n):
        if y2 is None:
            return None
        arr = np.asarray(y2, dtype=np.float64)
        if arr.ndim != 1 or len(arr) != n or not np.all(np.isfinite(arr)):
            raise ValueError("y2 must be a finite, 1D numeric outcome aligned with X and y")
        return arr

    def _require_y2_for_selection(self, y2, y2_cal=None):
        if any(c.target == "y2" for c in self._constraints_):
            if y2 is None or y2_cal is None:
                raise ValueError("A constraint targets y2: supply aligned y2 and y2_eval for calibration and selection")

    def _target_indices(self, y):
        return np.searchsorted(self.classes_, y) if self._is_classification else y

    def _initialize(self, X, y, names, classes=None):
        self.rules_ = []
        self._signatures_ = set()
        self.feature_names_in_ = names.copy()
        self.n_features_in_ = X.shape[1]
        self._next_rule_id_ = 0
        self._next_candidate_id_ = 0
        self.model_version_ = 0
        self.events_ = []
        self.temperature_ = 1.0
        self.n_samples_seen_ = 0
        self._global_secondary_n_ = 0.0
        self._global_secondary_sum_ = 0.0
        self._global_secondary_sum2_ = 0.0
        self.constraint_rejections_ = {}
        self._rejections_logged_ = 0
        if self._is_classification:
            self.classes_ = np.unique(y if classes is None else np.asarray(classes))
            if len(self.classes_) < 2:
                raise ValueError("Provide at least two possible classes; pass classes= on first partial_fit")
            if not np.all(np.isin(y, self.classes_)):
                raise ValueError("y contains label not declared in classes")
            if self.selection_metric in ("precision", "recall", "f1") and len(self.classes_) != 2:
                raise ValueError("precision, recall, and f1 selection metrics require binary classification")
            self._global_counts_ = np.zeros(len(self.classes_), dtype=np.float64)
            if self.prediction_mode == "any":
                if len(self.classes_) != 2:
                    raise ValueError("prediction_mode='any' requires exactly two classes")
                positive = self.classes_[-1] if self.positive_class is None else self.positive_class
                if not np.any(self.classes_ == positive):
                    raise ValueError(f"positive_class {positive!r} is not among the model classes")
                self.any_positive_class_ = positive
                self.any_positive_index_ = int(np.flatnonzero(self.classes_ == positive)[0])
        else:
            self._global_n_ = 0.0
            self._global_sum_ = 0.0
            self._global_sum2_ = 0.0
            self.hist_edges_ = None
            self._global_hist_ = None

    def _init_hist(self, y):
        if self._is_classification or self.hist_edges_ is not None:
            return
        q = np.quantile(y, np.linspace(0, 1, self.regression_bins + 1)[1:-1])
        internal = np.unique(q[np.isfinite(q)])
        self.hist_edges_ = np.r_[-np.inf, internal, np.inf]
        self._global_hist_ = np.zeros(len(self.hist_edges_) - 1, dtype=np.float64)

    def _bincodes(self, y):
        return np.searchsorted(self.hist_edges_[1:-1], y, side="right")

    def _observe_global(self, y, decay, y2=None):
        if self._is_classification:
            self._global_counts_ *= decay
            self._global_counts_ += np.bincount(self._target_indices(y),
                                                 minlength=len(self.classes_))
        else:
            self._global_n_ = self._global_n_ * decay + len(y)
            self._global_sum_ = self._global_sum_ * decay + float(np.sum(y))
            self._global_sum2_ = self._global_sum2_ * decay + float(np.dot(y, y))
            self._global_hist_ *= decay
            self._global_hist_ += np.bincount(self._bincodes(y),
                                               minlength=len(self._global_hist_))
        self.n_samples_seen_ += len(y)

        if y2 is not None:
            self._global_secondary_n_ = self._global_secondary_n_ * decay + len(y2)
            self._global_secondary_sum_ = self._global_secondary_sum_ * decay + float(y2.sum())
            self._global_secondary_sum2_ = self._global_secondary_sum2_ * decay + float(np.dot(y2, y2))

    def _observe_rule(self, rule, X, y, decay=1.0, y2=None):
        rule.decay_stats(decay)
        if y2 is not None:
            rule.decay_secondary(decay)
        mask = self._mask(X, rule.conditions)
        rule.n_seen += len(y)
        rule.n_matched += int(mask.sum())
        if self._is_classification:
            if rule.class_counts is None:
                rule.class_counts = np.zeros(len(self.classes_), dtype=np.float64)
                rule.exposure_class_counts = np.zeros(len(self.classes_), dtype=np.float64)
            rule.class_counts += np.bincount(self._target_indices(y[mask]),
                                              minlength=len(self.classes_))
            rule.exposure_class_counts += np.bincount(self._target_indices(y),
                                                       minlength=len(self.classes_))
        else:
            rule.exposure_sum_y += float(y.sum())
            rule.exposure_sum_y2 += float(np.dot(y, y))
            yy = y[mask]
            rule.sum_y += float(yy.sum())
            rule.sum_y2 += float(np.dot(yy, yy))
            if rule.hist_counts is None:
                rule.hist_counts = np.zeros(len(self.hist_edges_) - 1)
            rule.hist_counts += np.bincount(self._bincodes(yy),
                                             minlength=len(rule.hist_counts))
        if y2 is not None:
            vv = y2[mask]
            rule.secondary_n_seen += len(y2)
            rule.secondary_n_matched += len(vv)
            rule.secondary_sum += float(vv.sum())
            rule.secondary_sum2 += float(np.dot(vv, vv))
            rule.secondary_exposure_sum += float(y2.sum())
        return rule

    def _mask(self, X, conditions):
        if self.backend == "numba":
            features = np.asarray([c[0] for c in conditions], dtype=np.int32)
            ops = np.asarray([c[1] for c in conditions], dtype=np.int8)
            thresholds = np.asarray([c[2] for c in conditions], dtype=np.float64)
            return _mask_numba(X, features, ops, thresholds)
        return _mask_numpy(X, conditions)

    def _baseline(self):
        if self._is_classification:
            count = self._global_counts_ + 1e-9
            return count / count.sum()
        return np.array([self._global_sum_ / max(self._global_n_, 1e-12)])

    def _rule_value(self, rule, baseline=None):
        if baseline is None:
            baseline = self._baseline()
        if self._is_classification:
            return (rule.class_counts + self.smoothing * baseline) / (
                rule.n_matched + self.smoothing)
        if rule.n_matched <= 0:
            return baseline
        return np.asarray([rule.sum_y / rule.n_matched])

    def _format_rule(self, conditions):
        return " AND ".join(
            f"{self.feature_names_in_[f]} {'<=' if op == 0 else '>'} {t:.8g}"
            for f, op, t in conditions)

    def _tree_candidates(self, X, y, seed):
        rng = np.random.default_rng(seed)
        if len(X) < 2:
            return []
        n = min(len(X), self.max_batch_size)
        if self._is_classification and (self.bootstrap_strategy == "balanced" or
            (self.bootstrap_strategy == "mixed" and rng.random() < 0.5)):
            labels = np.unique(y)
            per_label = rng.choice(labels, size=n, replace=True)
            row_groups = {label: np.flatnonzero(y == label) for label in labels}
            rows = np.asarray([rng.choice(row_groups[label]) for label in per_label], dtype=int)
        else:
            rows = rng.integers(0, len(X), size=n)
        nf = max(1, min(X.shape[1], int(np.ceil(X.shape[1] * self.max_batch_features))))
        cols = np.sort(rng.choice(X.shape[1], size=nf, replace=False))
        depths = np.arange(1, self.max_depth + 1)
        dp = 0.65 ** (depths - 1)
        depth = int(rng.choice(depths, p=dp / dp.sum()))
        if self._is_classification:
            tree = DecisionTreeClassifier(
                criterion=rng.choice(["gini", "entropy"]),
                splitter=rng.choice(["best", "random"]),
                max_depth=depth, min_samples_leaf=2, random_state=int(seed))
        else:
            tree = DecisionTreeRegressor(
                criterion="squared_error", splitter=rng.choice(["best", "random"]),
                max_depth=depth, min_samples_leaf=2, random_state=int(seed))
        tree.fit(X[rows][:, cols], y[rows])
        t = tree.tree_
        rules = []
        def walk(node, path):
            if t.feature[node] == _tree.TREE_UNDEFINED:
                if path:
                    signature = _canonical(tuple(path))
                    if signature:
                        rules.append(signature)
                return
            f = int(cols[t.feature[node]])
            threshold = float(t.threshold[node])
            walk(int(t.children_left[node]), path + [(f, 0, threshold)])
            walk(int(t.children_right[node]), path + [(f, 1, threshold)])
        walk(0, [])
        return rules

    def _resolved_metric(self):
        if self.selection_metric != "auto":
            return self.selection_metric
        if not self._is_classification:
            return "mse"
        return ("f1" if self.prediction_mode == "any" else
                "balanced_accuracy" if self.prediction_mode == "vote" else "log_loss")

    def _loss(self, y, predictions, predicted_labels=None):
        metric = self._resolved_metric()
        if self._is_classification:
            if metric in ("precision", "recall", "f1"):
                if len(self.classes_) != 2:
                    raise ValueError(f"selection_metric={metric!r} requires binary classification")
                labels = (self.classes_[np.argmax(predictions, axis=1)]
                          if predicted_labels is None else predicted_labels)
                pos = (self.any_positive_class_ if self.prediction_mode == "any" else
                       self.classes_[-1] if self.positive_class is None else self.positive_class)
                if metric == "precision":
                    return 1 - float(precision_score(y == pos, labels == pos, zero_division=0))
                if metric == "recall":
                    return 1 - float(recall_score(y == pos, labels == pos, zero_division=0))
                return 1 - float(f1_score(y == pos, labels == pos, zero_division=0))
            if metric in ("accuracy", "balanced_accuracy"):
                labels = (self.classes_[np.argmax(predictions, axis=1)]
                          if predicted_labels is None else predicted_labels)
                if metric == "accuracy":
                    return 1 - float(accuracy_score(y, labels))
                # Use fixed class set (not only classes in a particular batch).
                recalls = []
                for label in self.classes_:
                    mask = y == label
                    if np.any(mask):
                        recalls.append(np.mean(labels[mask] == label))
                return 1 - float(np.mean(recalls))
            p = np.maximum(predictions[np.arange(len(y)), self._target_indices(y)], 1e-15)
            losses = -np.log(p)
            if self.selection_weighting == "balanced":
                labels = self._target_indices(y)
                counts = np.bincount(labels, minlength=len(self.classes_))
                weights = 1.0 / np.maximum(counts[labels], 1)
                return float(np.average(losses, weights=weights))
            return float(losses.mean())
        residual = predictions[:, 0] - y
        if metric == "mae":
            return float(np.mean(np.abs(residual)))
        if metric == "r2":
            return -float(r2_score(y, predictions[:, 0]))
        return float(np.mean(residual ** 2))

    def _any_rule_eligible(self, rule, baseline):
        """Keep rules positively associated with the selected class vs. base rate.

        A rare positive may have P(positive|rule) < .5 yet show strong lift.
        `any_min_positive_probability` optionally imposes an absolute minimum.
        Validation-set precision can be required via RuleConstraint.
        """
        if self.prediction_mode != "any":
            return True
        proba = self._rule_value(rule, baseline)
        p = proba[self.any_positive_index_]
        return (p > baseline[self.any_positive_index_] + 1e-12 and
                (self.any_min_positive_probability is None or
                 p >= self.any_min_positive_probability))

    def _any_predictions(self, counts):
        positive = np.asarray(counts) > 0
        out = np.zeros((len(positive), 2), dtype=np.float64)
        out[:, self.any_positive_index_] = positive.astype(np.float64)
        out[:, 1 - self.any_positive_index_] = (~positive).astype(np.float64)
        return out, self.classes_[np.where(positive, self.any_positive_index_,
                                          1 - self.any_positive_index_)]

    def _current_any_counts(self, masks, n):
        if self.prediction_mode != "any":
            return None
        counts = np.zeros(n, dtype=np.int32)
        for rule in self.rules_:
            counts += masks[rule.rule_id].astype(np.int32)
        return counts

    def _vote_value(self, rule, baseline):
        v = np.zeros(len(self.classes_), dtype=np.float64)
        v[int(np.argmax(self._rule_value(rule, baseline)))] = 1.0
        return v

    def _state_outputs(self, numerator, denominator, votes, baseline, *, any_counts=None):
        if self._is_classification and self.prediction_mode == "any":
            if any_counts is None:
                raise ValueError("ANY requires coverage counts for evaluation")
            return self._any_predictions(any_counts)
        soft = numerator / denominator[:, None]
        if not self._is_classification:
            return soft, None
        if votes is None:
            return soft, self.classes_[np.argmax(soft, axis=1)]
        vote_n = votes.sum(axis=1)
        proba = np.divide(votes, vote_n[:, None], out=np.zeros_like(votes),
                          where=vote_n[:, None] > 0)
        empty = vote_n <= 0
        proba[empty] = baseline
        # Resolve a tie deterministically: soft estimates, class prior, class order.
        tied = np.isclose(proba, proba.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
        among_tied = np.where(tied, soft, -np.inf)
        best_soft = np.isclose(among_tied, among_tied.max(axis=1, keepdims=True),
                               rtol=0, atol=1e-12)
        # np.argmax breaks the final exact class-order tie deterministically.
        indices = np.argmax(np.where(best_soft, baseline[None, :], -np.inf), axis=1)
        return proba, self.classes_[indices]

    def _current_votes(self, masks, baseline, n):
        if not self._is_classification or self.prediction_mode != "vote":
            return None
        votes = np.zeros((n, len(baseline)), dtype=np.float64)
        for rule in self.rules_:
            votes[masks[rule.rule_id]] += self._vote_value(rule, baseline)
        return votes

    def _class_of_interest(self, c):
        if not self._is_classification:
            raise ValueError(f"Constraint {c.name!r} requires a classifier")
        label = c.positive_class
        if label is None:
            if len(self.classes_) != 2:
                raise ValueError(f"Constraint {c.name!r}: positive_class required for multiclass")
            label = self.any_positive_class_ if self.prediction_mode == "any" else self.classes_[-1]
        if not np.any(self.classes_ == label):
            raise ValueError(f"Constraint {c.name!r}: unknown positive_class {label!r}")
        return label

    def _metric_value(self, c, y, y2, *, mask=None, predictions=None,
                      predicted_labels=None):
        """Evaluate a numerical constraint metric on never-fit selection data."""
        arr = y if c.target == "y" else y2
        if arr is None:
            raise ValueError(f"Constraint {c.name!r} uses y2, but y2_eval was not supplied")
        context = {"scope": c.scope, "target": c.target, "y": y, "y2": y2,
                   "mask": mask, "predictions": predictions,
                   "predicted_labels": predicted_labels,
                   "positive_class": c.positive_class,
                   "decision_threshold": c.decision_threshold,
                   "classes": getattr(self, "classes_", None), "model": self}
        if callable(c.metric):
            result = float(c.metric(context))
            return result
        metric = c.metric
        if c.scope == "rule":
            if mask is None:
                raise ValueError("rule constraint requires candidate rule match mask")
            support = int(mask.sum())
            if metric == "support":
                return float(support)
            if metric == "coverage":
                return float(mask.mean())
            if metric in ("mean", "sum", "std", "mean_shift"):
                vals = np.asarray(arr, dtype=float)
                if not support:
                    return np.nan
                if metric == "mean":
                    return float(vals[mask].mean())
                if metric == "sum":
                    return float(vals[mask].sum())
                if metric == "std":
                    return float(vals[mask].std())
                return float(vals[mask].mean() - vals.mean())
            if metric in ("precision", "recall", "lift"):
                if c.target != "y":
                    raise ValueError(f"{metric} is defined for categorical primary y only")
                positive = y == self._class_of_interest(c)
                if metric == "recall":
                    return float(np.mean(mask[positive])) if np.any(positive) else np.nan
                prec = float(np.mean(positive[mask])) if support else np.nan
                if metric == "precision":
                    return prec
                base_rate = float(positive.mean())
                return prec / base_rate if base_rate > 0 else np.nan
            raise ValueError(f"Unsupported rule metric: {metric!r}")

        if predictions is None:
            raise ValueError("ensemble constraint requires predictions")
        flat = predictions[:, 0] if not self._is_classification else None
        if metric in ("mae", "mse", "r2"):
            if self._is_classification:
                raise ValueError(f"{metric} requires a regressor")
            target = np.asarray(arr, dtype=float)
            if metric == "mae":
                return float(np.mean(np.abs(flat - target)))
            if metric == "mse":
                return float(np.mean((flat - target)**2))
            return float(r2_score(target, flat))
        if metric in ("accuracy", "balanced_accuracy", "log_loss", "precision", "recall", "f1", "false_positive_rate", "review_rate"):
            if c.target != "y" or not self._is_classification:
                raise ValueError(f"{metric} requires categorical primary y")
            labels = predicted_labels
            if c.decision_threshold is not None:
                pos = self._class_of_interest(c)
                ix = int(np.flatnonzero(self.classes_ == pos)[0])
                selected = predictions[:, ix] >= c.decision_threshold
                if metric in ("accuracy", "balanced_accuracy", "log_loss"):
                    raise ValueError("decision_threshold only works with binary decision metrics")
            elif labels is not None:
                pos = self._class_of_interest(c) if metric in ("precision", "recall", "f1", "false_positive_rate", "review_rate") else None
                selected = labels == pos if pos is not None else None
            else:
                labels = self.classes_[np.argmax(predictions, axis=1)]
                pos = self._class_of_interest(c) if metric in ("precision", "recall", "f1", "false_positive_rate", "review_rate") else None
                selected = labels == pos if pos is not None else None
            if metric == "accuracy":
                return float(accuracy_score(y, labels))
            if metric == "balanced_accuracy":
                return float(balanced_accuracy_score(y, labels))
            if metric == "log_loss":
                return float(-np.mean(np.log(np.clip(
                    predictions[np.arange(len(y)), self._target_indices(y)], 1e-15, 1))))
            truth = y == pos
            if metric == "precision":
                return float(precision_score(truth, selected, zero_division=0))
            if metric == "recall":
                return float(recall_score(truth, selected, zero_division=0))
            if metric == "f1":
                return float(f1_score(truth, selected, zero_division=0))
            if metric == "false_positive_rate":
                return float(np.mean(selected[~truth])) if np.any(~truth) else np.nan
            return float(selected.mean())

        if metric in ("selected_sum", "selected_mean", "selected_rate", "captured_positive_value", "captured_positive_value_rate"):
            if c.target != "y2":
                raise ValueError(f"{metric} requires target='y2'")
            if self._is_classification:
                pos = self._class_of_interest(c)
                ix = int(np.flatnonzero(self.classes_ == pos)[0])
                selected = (predictions[:, ix] >= c.decision_threshold
                            if c.decision_threshold is not None else predicted_labels == pos)
            else:
                if c.decision_threshold is None:
                    raise ValueError("For regression selected_* metrics require decision_threshold")
                selected = flat >= c.decision_threshold
            if metric == "selected_sum":
                return float(y2[selected].sum())
            if metric == "selected_mean":
                return float(y2[selected].mean()) if selected.any() else np.nan
            if metric == "selected_rate":
                return float(selected.mean())
            if not self._is_classification:
                raise ValueError("captured_positive_value metrics require a classifier")
            if (y2 < 0).any():
                raise ValueError("captured_positive_value metrics require nonnegative y2 values")
            truth = y == pos
            captured = float(y2[truth & selected].sum())
            if metric == "captured_positive_value":
                return captured
            total = float(y2[truth].sum())
            return captured / total if total > 0 else np.nan
        raise ValueError(f"Unsupported ensemble metric: {metric!r}")

    def _check_constraint(self, c, val, before=None):
        checks = []
        if c.threshold is not None:
            checks.append(val >= c.threshold if c.operator == ">=" else val <= c.threshold)
        if c.min_delta is not None:
            if before is None:
                raise ValueError("Ensemble delta comparison requires baseline metric")
            delta = val - before if c.direction == "maximize" else before - val
            checks.append(delta >= c.min_delta - 1e-12)
        return bool(np.isfinite(val) and (before is None or np.isfinite(before)) and all(checks))

    def _eval_constraints(self, scope, y, y2, *, mask=None, predictions=None,
                          predicted_labels=None, before_predictions=None,
                          before_labels=None):
        measurements = {}
        for c in self._constraints_:
            if c.scope != scope:
                continue
            value = self._metric_value(c, y, y2, mask=mask,
                                       predictions=predictions, predicted_labels=predicted_labels)
            previous = None
            if c.min_delta is not None:
                previous = self._metric_value(c, y, y2, predictions=before_predictions,
                                              predicted_labels=before_labels)
            passed = self._check_constraint(c, value, previous)
            measurements[c.name] = {"metric": c.metric if isinstance(c.metric, str) else getattr(c.metric, "__name__", "custom"),
                                    "value": float(value), "before": None if previous is None else float(previous),
                                    "passed": passed}
            if not passed:
                return False, measurements
        return True, measurements

    def _record_rejection(self, candidate_id, stage, measured):
        self.constraint_rejections_[stage] = self.constraint_rejections_.get(stage, 0) + 1
        if self.log_rejections and self._rejections_logged_ < self.max_rejection_events:
            self.events_.append({"version": self.model_version_, "event": "reject", "stage": stage,
                                 "candidate_id": candidate_id, "constraints": measured})
            self._rejections_logged_ += 1

    def _current_sums(self, X, baseline, *, cache_masks=True):
        numerator = np.broadcast_to(self.prior_strength * baseline, (len(X), len(baseline))).copy()
        denominator = np.full(len(X), self.prior_strength, dtype=np.float64)
        masks = {}
        for rule in self.rules_:
            mask = self._mask(X, rule.conditions)
            if cache_masks:
                masks[rule.rule_id] = mask
            denominator[mask] += 1.0
            numerator[mask] += self._rule_value(rule, baseline)
        return numerator, denominator, masks

    def _discover(self, X_dis, y_dis, X_cal, y_cal, X_val, y_val,
                  y2_cal=None, y2_val=None):
        if len(X_dis) < 2 or len(X_cal) < 2 or len(X_val) < 2 or self.max_iter == 0:
            return
        self._require_y2_for_selection(y2_val, y2_cal)
        rng = np.random.default_rng(int(self._rng_.integers(0, 2**31 - 1)))
        prior = self._baseline()
        num, den, masks = self._current_sums(X_val, prior)
        votes = self._current_votes(masks, prior, len(X_val))
        any_counts = self._current_any_counts(masks, len(X_val))
        current_pred, current_labels = self._state_outputs(num, den, votes, prior, any_counts=any_counts)
        current_loss = self._loss(y_val, current_pred, current_labels)
        no_change = 0
        seen = set(self._signatures_)
        for start in range(0, self.max_iter, self.batch_trees):
            seeds = rng.integers(1, 2**31 - 1, size=min(self.batch_trees, self.max_iter - start))
            if self.n_jobs != 1:
                tree_groups = Parallel(n_jobs=self.n_jobs, prefer="threads")(
                    delayed(self._tree_candidates)(X_dis, y_dis, int(s)) for s in seeds)
            else:
                tree_groups = [self._tree_candidates(X_dis, y_dis, int(s)) for s in seeds]
            improved_this_batch = 0
            for candidates in tree_groups:
                for conditions in candidates:
                    if conditions in seen:
                        continue
                    seen.add(conditions)
                    if self.max_rules == 0:
                        continue
                    candidate_id = f"C{self._next_candidate_id_:08d}"
                    self._next_candidate_id_ += 1
                    rule = TwigRule(rule_id=f"R{self._next_rule_id_:06d}",
                                    conditions=conditions, created_version=self.model_version_,
                                    candidate_id=candidate_id)
                    self._observe_rule(rule, X_cal, y_cal, y2=y2_cal)
                    if rule.n_matched < self.min_support:
                        continue
                    if not self._any_rule_eligible(rule, prior):
                        self._record_rejection(candidate_id, "any_positive_class", {
                            "positive_probability": float(self._rule_value(rule, prior)[self.any_positive_index_])})
                        continue
                    m = self._mask(X_val, conditions)
                    if int(m.sum()) < 2:
                        continue
                    rule_ok, rule_metrics = self._eval_constraints(
                        "rule", y_val, y2_val, mask=m)
                    if not rule_ok:
                        self._record_rejection(candidate_id, "rule", rule_metrics)
                        continue
                    value = self._rule_value(rule, prior)
                    vote_value = self._vote_value(rule, prior) if votes is not None else None
                    drop_rule = None
                    if len(self.rules_) >= self.max_rules:
                        # Approximate replacement: drop rule with smallest recorded gain.
                        drop_rule = min(self.rules_, key=lambda r: r.last_gain)
                        old_mask = masks[drop_rule.rule_id]
                        drop_value = self._rule_value(drop_rule, prior)
                        tmp_num = num - old_mask[:, None] * drop_value
                        tmp_den = den - old_mask.astype(np.float64)
                        tmp_votes = (votes - old_mask[:, None] * self._vote_value(drop_rule, prior)
                                     if votes is not None else None)
                        tmp_any = any_counts - old_mask.astype(np.int32) if any_counts is not None else None
                    else:
                        tmp_num, tmp_den, tmp_votes, tmp_any = num, den, votes, any_counts
                    new_num = tmp_num + m[:, None] * value
                    new_den = tmp_den + m.astype(np.float64)
                    new_votes = tmp_votes + m[:, None] * vote_value if votes is not None else None
                    new_any = tmp_any + m.astype(np.int32) if tmp_any is not None else None
                    new_pred, new_labels = self._state_outputs(new_num, new_den, new_votes, prior, any_counts=new_any)
                    loss = self._loss(y_val, new_pred, new_labels)
                    gain = current_loss - loss
                    if gain <= self.min_improvement:
                        continue
                    ensemble_ok, ensemble_metrics = self._eval_constraints(
                        "ensemble", y_val, y2_val,
                        predictions=new_pred, predicted_labels=new_labels,
                        before_predictions=current_pred, before_labels=current_labels)
                    if not ensemble_ok:
                        self._record_rejection(candidate_id, "ensemble", ensemble_metrics)
                        continue
                    self._next_rule_id_ += 1
                    rule.last_gain = gain
                    rule.acceptance_metrics = {**rule_metrics, **ensemble_metrics}
                    if drop_rule is not None:
                        self.rules_.remove(drop_rule)
                        self._signatures_.remove(drop_rule.conditions)
                        del masks[drop_rule.rule_id]
                        self.events_.append({"version": self.model_version_, "event": "replace_drop",
                                             "rule_id": drop_rule.rule_id, "replacement_rule_id": rule.rule_id})
                    self.rules_.append(rule)
                    self._signatures_.add(conditions)
                    masks[rule.rule_id] = m
                    num, den, votes, any_counts = new_num, new_den, new_votes, new_any
                    current_pred, current_labels = new_pred, new_labels
                    current_loss = loss
                    improved_this_batch += 1
                    self.events_.append({"version": self.model_version_, "event": "add",
                                         "rule_id": rule.rule_id, "candidate_id": candidate_id,
                                         "gain": float(gain),
                                         "support": float(rule.n_matched),
                                         "selection_metric": self._resolved_metric(),
                                         "prediction_mode": self.prediction_mode,
                                         "constraints": rule.acceptance_metrics})
            no_change = 0 if improved_this_batch else no_change + len(seeds)
            if self.verbose:
                print(f"trees={start + len(seeds)} rules={len(self.rules_)} "
                      f"loss={current_loss:.6f} no_improve={no_change}")
            if no_change >= self.n_iter_no_change:
                break
        self.validation_loss_ = current_loss

    def _split_data(self, X, y, y2, has_external_validation):
        rng_state = int(self._rng_.integers(0, 2**31 - 1))
        strat = y if self._is_classification and np.min(np.unique(y, return_counts=True)[1]) >= 3 else None
        indices = np.arange(len(X))
        if not has_external_validation:
            # Stratification can still be impossible on very tiny data.
            try:
                work_ix, val_ix = train_test_split(
                    indices, test_size=self.validation_fraction, random_state=rng_state,
                    stratify=strat)
            except ValueError:
                work_ix, val_ix = train_test_split(
                    indices, test_size=self.validation_fraction, random_state=rng_state)
        else:
            work_ix, val_ix = indices, None
        rng_state = int(self._rng_.integers(0, 2**31 - 1))
        try:
            dis_ix, cal_ix = train_test_split(
                work_ix, test_size=self.calibration_fraction,
                random_state=rng_state,
                stratify=(y[work_ix] if self._is_classification and
                          np.min(np.unique(y[work_ix], return_counts=True)[1]) >= 3 else None))
        except ValueError:
            dis_ix, cal_ix = train_test_split(
                work_ix, test_size=self.calibration_fraction, random_state=rng_state)
        def sub(ix):
            if ix is None:
                return None, None, None
            return X[ix], y[ix], None if y2 is None else y2[ix]
        return (*sub(dis_ix), *sub(cal_ix), *sub(val_ix))

    def _limit_val(self, X, y, y2=None):
        if len(X) > self.max_validation_samples:
            sel = self._rng_.choice(len(X), size=self.max_validation_samples, replace=False)
            return np.ascontiguousarray(X[sel]), y[sel], None if y2 is None else y2[sel]
        return X, y, y2

    def fit(self, X, y, feature_names=None, X_eval=None, y_eval=None, classes=None,
            y2=None, y2_eval=None):
        self._validate_params()
        X, names = self._prepare_X(X, feature_names=feature_names)
        y = self._prepare_y(y, len(X))
        y2 = self._prepare_y2(y2, len(X))
        if len(X) < 12:
            raise ValueError("fit needs >=12 records for discovery/calibration/validation splits")
        self._initialize(X, y, names, classes=classes)
        self._rng_ = np.random.default_rng(self.random_state)
        external = X_eval is not None or y_eval is not None
        if external and (X_eval is None or y_eval is None):
            raise ValueError("X_eval and y_eval must both be supplied")
        if not external and y2_eval is not None:
            raise ValueError("y2_eval requires X_eval and y_eval")
        X_dis, y_dis, y2_dis, X_cal, y_cal, y2_cal, X_val, y_val, y2_val = self._split_data(X, y, y2, external)
        if external:
            X_val, _ = self._prepare_X(X_eval, feature_names=feature_names, fitted=True)
            y_val = self._prepare_y(y_eval, len(X_val), fitted=True)
            y2_val = self._prepare_y2(y2_eval, len(X_val))
        X_val, y_val, y2_val = self._limit_val(X_val, y_val, y2_val)
        self._require_y2_for_selection(y2_val, y2_cal)
        self._init_hist(y_cal)
        self._observe_global(y_cal, decay=1.0, y2=y2_cal)
        baseline = self._baseline()
        if self.prediction_mode == "any":
            initial_pred, labels = self._any_predictions(np.zeros(len(X_val), dtype=np.int32))
        else:
            initial_pred = np.broadcast_to(baseline, (len(X_val), len(baseline)))
            labels = self.classes_[np.argmax(initial_pred, axis=1)] if self._is_classification else None
        self.validation_loss_ = self._loss(y_val, initial_pred, labels)
        self._discover(X_dis, y_dis, X_cal, y_cal, X_val, y_val,
                       y2_cal=y2_cal, y2_val=y2_val)
        return self

    def calibrate(self, X, y, *, y2=None, decay=None):
        """Update each rule's empirical class counts / target moments in-place.

        No new rules are fitted. Use a *new* labeled batch, not the training or
        selection holdout again. For drift handling, pass decay in (0,1].
        """
        check_is_fitted(self, "rules_")
        X, _ = self._prepare_X(X, fitted=True)
        y = self._prepare_y(y, len(X), fitted=True)
        y2 = self._prepare_y2(y2, len(X))
        if len(X) == 0:
            raise ValueError("Cannot calibrate on an empty batch")
        rate = self.decay if decay is None else decay
        if not 0 < rate <= 1:
            raise ValueError("decay must be in (0,1]")
        self._observe_global(y, decay=rate, y2=y2)
        for rule in self.rules_:
            self._observe_rule(rule, X, y, decay=rate, y2=y2)
        self.model_version_ += 1
        self.temperature_ = 1.0  # old global probability calibration is stale
        self.events_.append({"version": self.model_version_, "event": "calibrate",
                             "n_rows": len(X), "decay": rate, "has_y2": y2 is not None})
        return self

    def partial_fit(self, X, y, *, classes=None, feature_names=None,
                    X_eval=None, y_eval=None, discover=True,
                    y2=None, y2_eval=None):
        """Update old rule statistics, then optionally discover new tree rules.

        The input is split into a non-selection update portion and a selection
        portion. Existing rules see all update rows; new rules calibrate on the
        discovery-disjoint calibration subset. None of the selection rows are
        added to sufficient statistics.
        """
        if not hasattr(self, "rules_"):
            # Bootstrap online from even one observation. Rule discovery can
            # begin on a later batch large enough for three-way splitting.
            self._validate_params()
            first_X, first_names = self._prepare_X(X, feature_names=feature_names)
            first_y = self._prepare_y(y, len(first_X))
            first_y2 = self._prepare_y2(y2, len(first_X))
            if len(first_X) < 1:
                raise ValueError("partial_fit requires at least one observation")
            if len(first_X) < 12:
                if X_eval is not None or y_eval is not None or y2_eval is not None:
                    raise ValueError("Selection data is not used with tiny initialization batches")
                self._initialize(first_X, first_y, first_names, classes=classes)
                self._rng_ = np.random.default_rng(self.random_state)
                self._init_hist(first_y)
                self._observe_global(first_y, decay=1.0, y2=first_y2)
                self.validation_loss_ = np.nan
                self.events_.append({"version": 0, "event": "init_small_batch",
                                     "n_rows": len(first_X)})
                return self
            return self.fit(X, y, feature_names=feature_names,
                            X_eval=X_eval, y_eval=y_eval, classes=classes,
                            y2=y2, y2_eval=y2_eval)
        X, _ = self._prepare_X(X, feature_names=feature_names, fitted=True)
        y = self._prepare_y(y, len(X), fitted=True)
        y2 = self._prepare_y2(y2, len(X))
        if self._is_classification and classes is not None and not np.array_equal(np.unique(classes), self.classes_):
            raise ValueError("classes must match the initial classes")
        if len(X) < 12:
            if X_eval is not None or y_eval is not None or y2_eval is not None:
                raise ValueError("Selection data is not used with tiny update batches")
            self.calibrate(X, y, y2=y2)
            self.events_.append({"version": self.model_version_, "event": "discovery_deferred",
                                 "n_rows": len(X)})
            return self
        external = X_eval is not None or y_eval is not None
        if external and (X_eval is None or y_eval is None):
            raise ValueError("X_eval and y_eval must both be supplied")
        if not external and y2_eval is not None:
            raise ValueError("y2_eval requires X_eval and y_eval")
        if not discover:
            # No selection takes place: observe the entire fresh update batch.
            if external:
                raise ValueError("X_eval/y_eval are unused when discover=False; use calibrate instead")
            return self.calibrate(X, y, y2=y2)
        X_dis, y_dis, y2_dis, X_cal, y_cal, y2_cal, X_val, y_val, y2_val = self._split_data(X, y, y2, external)
        if external:
            X_val, _ = self._prepare_X(X_eval, feature_names=feature_names, fitted=True)
            y_val = self._prepare_y(y_eval, len(X_val), fitted=True)
            y2_val = self._prepare_y2(y2_eval, len(X_val))
        X_val, y_val, y2_val = self._limit_val(X_val, y_val, y2_val)
        self._require_y2_for_selection(y2_val, y2_cal)
        X_update = np.concatenate([X_dis, X_cal])
        y_update = np.concatenate([y_dis, y_cal])
        y2_update = np.concatenate([y2_dis, y2_cal]) if y2 is not None else None
        self.calibrate(X_update, y_update, y2=y2_update)
        baseline = self._baseline()
        num, den, masks = self._current_sums(X_val, baseline)
        votes = self._current_votes(masks, baseline, len(X_val))
        any_counts = self._current_any_counts(masks, len(X_val))
        pred, labels = self._state_outputs(num, den, votes, baseline, any_counts=any_counts)
        self.validation_loss_ = self._loss(y_val, pred, labels)
        if discover:
            self._discover(X_dis, y_dis, X_cal, y_cal, X_val, y_val,
                           y2_cal=y2_cal, y2_val=y2_val)
        return self

    def _packed(self, baseline, *, vote=False, any_mode=False):
        starts = [0]
        fs, ops, thresholds, values = [], [], [], []
        for rule in self.rules_:
            for f, op, t in rule.conditions:
                fs.append(f); ops.append(op); thresholds.append(t)
            starts.append(len(fs))
            if any_mode:
                value = np.zeros(2, dtype=np.float64)
                value[self.any_positive_index_] = 1.0
            else:
                value = self._vote_value(rule, baseline) if vote else self._rule_value(rule, baseline)
            values.append(value)
        return (np.asarray(starts, dtype=np.int64),
                np.asarray(fs, dtype=np.int32),
                np.asarray(ops, dtype=np.int8),
                np.asarray(thresholds, dtype=np.float64),
                np.asarray(values, dtype=np.float64).reshape(len(self.rules_), len(baseline)))

    def _predict_raw(self, X, *, mode=None):
        mode = self.prediction_mode if mode is None else mode
        any_mode = self._is_classification and mode == "any"
        baseline = self._baseline()
        if any_mode:
            baseline = np.zeros(2, dtype=np.float64)
            baseline[1 - self.any_positive_index_] = 1.0  # no matches => negative
        if not self.rules_:
            return np.broadcast_to(baseline, (len(X), len(baseline))).copy()
        vote = self._is_classification and mode == "vote"
        if self.backend == "numba":
            starts, fs, ops, thresholds, vals = self._packed(baseline, vote=vote, any_mode=any_mode)
            return _predict_numba(X, starts, fs, ops, thresholds, vals,
                                  np.ones(len(self.rules_), dtype=np.float64),
                                  baseline, 0.0 if (vote or any_mode) else float(self.prior_strength))
        if self.backend == "cupy":
            return self._predict_cupy(X, mode=mode)
        if any_mode:
            # Boolean OR; short-circuit once all rows are covered.
            covered = np.zeros(len(X), dtype=np.bool_)
            for rule in self.rules_:
                covered |= self._mask(X, rule.conditions)
                if covered.all():
                    break
            return self._any_predictions(covered)[0]
        if vote:
            # A single pass with no retained per-rule mask table. Soft estimates
            # are computed separately only when the final class vote is tied.
            votes = np.zeros((len(X), len(baseline)), dtype=np.float64)
            for rule in self.rules_:
                mask = self._mask(X, rule.conditions)
                votes[mask, int(np.argmax(self._rule_value(rule, baseline)))] += 1.0
            totals = votes.sum(axis=1)
            out = np.divide(votes, totals[:, None], out=np.zeros_like(votes),
                            where=totals[:, None] > 0)
            out[totals == 0] = baseline
            return out
        numerator, denominator, _ = self._current_sums(X, baseline, cache_masks=False)
        return numerator / denominator[:, None]

    def _cupy_parameters(self, *, mode=None):
        import cupy as cp
        chosen_mode = self.prediction_mode if mode is None else mode
        any_mode = self._is_classification and chosen_mode == "any"
        baseline = self._baseline()
        if any_mode:
            baseline = np.zeros(2, dtype=np.float64)
            baseline[1 - self.any_positive_index_] = 1.0
        vote = self._is_classification and chosen_mode == "vote"
        starts, fs, ops, thresholds, values = self._packed(baseline, vote=vote, any_mode=any_mode)
        return tuple(cp.asarray(v) for v in (starts, fs, ops, thresholds, values,
                                               baseline))

    def _predict_cupy(self, X, parameters=None, *, mode=None):
        import cupy as cp
        global _CUPY_KERNEL
        if _CUPY_KERNEL is None:
            _CUPY_KERNEL = cp.RawKernel(_CUPY_KERNEL_SRC, "twig_predict",
                                        options=("--std=c++11",))
        starts, fs, ops, thresholds, values, prior = (
            parameters if parameters is not None else self._cupy_parameters(mode=mode))
        X_gpu = cp.asarray(X, dtype=cp.float32, order="C")
        out = cp.empty((len(X), len(prior)), dtype=cp.float64)
        threads = 128
        blocks = (len(X) + threads - 1) // threads
        chosen_mode = self.prediction_mode if mode is None else mode
        vote = self._is_classification and chosen_mode == "vote"
        any_mode = self._is_classification and chosen_mode == "any"
        if blocks:
            _CUPY_KERNEL((blocks,), (threads,),
                         (X_gpu, np.int64(len(X)), np.int32(X.shape[1]),
                          starts, fs, ops, thresholds, values,
                          np.int32(len(self.rules_)), prior,
                          np.float64(0.0 if (vote or any_mode) else self.prior_strength), np.int32(len(prior)), out))
        return cp.asnumpy(out)

    def _predict_chunks(self, X, *, mode=None):
        outputs = []
        params_gpu = self._cupy_parameters(mode=mode) if self.backend == "cupy" and self.rules_ else None
        for start in range(0, len(X), self.inference_batch_size):
            chunk = X[start:start + self.inference_batch_size]
            if params_gpu is not None:
                outputs.append(self._predict_cupy(chunk, params_gpu, mode=mode))
            else:
                outputs.append(self._predict_raw(chunk, mode=mode))
        return np.vstack(outputs) if outputs else np.empty((0, len(self._baseline())))

    def _resolve_vote_ties(self, X, vote_probs):
        indices = np.argmax(vote_probs, axis=1)
        candidates = np.isclose(vote_probs, vote_probs.max(axis=1, keepdims=True),
                                rtol=0, atol=1e-12)
        ties = candidates.sum(axis=1) > 1
        if np.any(ties):
            baseline = self._baseline()
            soft = self._predict_chunks(X[ties], mode="probability")
            among_tied = np.where(candidates[ties], soft, -np.inf)
            best_soft = np.isclose(among_tied, among_tied.max(axis=1, keepdims=True),
                                   rtol=0, atol=1e-12)
            indices[ties] = np.argmax(np.where(best_soft, baseline[None, :], -np.inf), axis=1)
        return self.classes_[indices]

    def _temperature_scale(self, prob):
        if self.temperature_ == 1.0:
            return prob
        logp = np.log(np.clip(prob, 1e-15, 1.0)) / self.temperature_
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p / p.sum(axis=1, keepdims=True)

    def predict_with_audit(self, X, *, feature_names=None, max_rows=100):
        """Return predictions and per-record triggered rule IDs/values/conditions.

        Explicit max_rows guard prevents accidental huge audit payloads. Raw target
        statistics are exposed on each rule; no original rows are retained.
        """
        check_is_fitted(self, "rules_")
        X, _ = self._prepare_X(X, feature_names=feature_names, fitted=True)
        if len(X) > max_rows:
            raise ValueError(f"Audit limited to {max_rows} rows; pass max_rows explicitly")
        if self._is_classification:
            predictions = self.predict_proba(X, feature_names=list(self.feature_names_in_))
            predicted_classes = self.predict(X, feature_names=list(self.feature_names_in_))
        else:
            predictions = self.predict(X, feature_names=list(self.feature_names_in_))
            predicted_classes = None
        baseline = self._baseline()
        audit = [{"model_version": self.model_version_,
                  "baseline": baseline.tolist() if self._is_classification else float(baseline[0]),
                  "output": predictions[i].tolist() if self._is_classification else float(predictions[i]),
                  "temperature": (self.temperature_ if self._is_classification and
                                  self.prediction_mode == "probability" else None),
                  "aggregation": ("Boolean OR of accepted positive-class rules; no matches => negative"
                                  if self._is_classification and self.prediction_mode == "any"
                                  else "hard vote fractions; ties use soft probabilities then prior"
                                  if self._is_classification and self.prediction_mode == "vote"
                                  else "mean of triggered rule estimates and weighted prior"),
                  "positive_class": (self.any_positive_class_ if self._is_classification and
                                     self.prediction_mode == "any" else None),
                  "predicted_class": (predicted_classes[i].item()
                                      if isinstance(predicted_classes[i], np.generic)
                                      else predicted_classes[i]) if self._is_classification else None,
                  "triggered_rules": []} for i in range(len(X))]
        for rule in self.rules_:
            rows = np.flatnonzero(self._mask(X, rule.conditions))
            val = self._rule_value(rule, baseline)
            info = {"rule_id": rule.rule_id, "logic": self._format_rule(rule.conditions),
                    "effective_support": float(rule.n_matched),
                    "support_rate": float(rule.n_matched / max(rule.n_seen, 1e-12)),
                    "estimate": dict(zip(map(str, self.classes_), map(float, val)))
                    if self._is_classification else float(val[0]),
                    "vote": (str(self.any_positive_class_) if self.prediction_mode == "any" else
                             str(self.classes_[np.argmax(val)]) if self._is_classification else None)}
            for ix in rows:
                audit[ix]["triggered_rules"].append(info.copy())
        return predictions, audit

    def get_model_rules(self):
        check_is_fitted(self, "rules_")
        rows = []
        prior = self._baseline()
        for r in self.rules_:
            vals = self._rule_value(r, prior)
            row = {"rule_id": r.rule_id, "logic": self._format_rule(r.conditions),
                   "candidate_id": r.candidate_id,
                   "n_conditions": len(r.conditions), "conditions": r.conditions,
                   "n_matched": float(r.n_matched), "n_seen": float(r.n_seen),
                   "support_rate": r.n_matched / max(r.n_seen, 1e-12),
                   "created_version": r.created_version, "last_gain": r.last_gain,
                   "acceptance_metrics": r.acceptance_metrics.copy(),
                   "y2_n_matched": r.secondary_n_matched,
                   "y2_n_seen": r.secondary_n_seen,
                   "y2_sum": r.secondary_sum,
                   "y2_mean": (r.secondary_sum / r.secondary_n_matched
                               if r.secondary_n_matched else np.nan),
                   "y2_std": (np.sqrt(max(0.0, r.secondary_sum2 / r.secondary_n_matched
                                                 - (r.secondary_sum / r.secondary_n_matched) ** 2))
                              if r.secondary_n_matched else np.nan),
                   "y2_exposure_mean": (r.secondary_exposure_sum / r.secondary_n_seen
                                        if r.secondary_n_seen else np.nan)}
            if self._is_classification:
                row["class_counts"] = dict(zip(map(str, self.classes_), map(float, r.class_counts)))
                row["exposure_class_counts"] = dict(zip(map(str, self.classes_), map(float, r.exposure_class_counts)))
                matched_rates = r.class_counts / max(r.n_matched, 1e-12)
                exposure_rates = r.exposure_class_counts / max(r.n_seen, 1e-12)
                row["class_lift_vs_exposure"] = dict(zip(
                    map(str, self.classes_), map(float, matched_rates / np.maximum(exposure_rates, 1e-12))))
                row["class_probabilities"] = dict(zip(map(str, self.classes_), map(float, vals)))
                row["dominant_class"] = self.classes_[int(np.argmax(vals))]
                if self.prediction_mode == "any":
                    row["any_predicts_class"] = self.any_positive_class_
                    row["any_positive_probability"] = float(vals[self.any_positive_index_])
                    row["any_positive_lift"] = float(vals[self.any_positive_index_] / max(prior[self.any_positive_index_], 1e-12))
                dominant = int(np.argmax(vals))
                count = r.class_counts[dominant]
                n = r.n_matched
                row["dominant_class_rate"] = float(count / n) if n else np.nan
                # Jeffreys intervals approximate uncertainty even with decayed counts.
                row["dominant_rate_ci95"] = (
                    float(beta_dist.ppf(.025, count + .5, n - count + .5)),
                    float(beta_dist.ppf(.975, count + .5, n - count + .5))) if n else (np.nan, np.nan)
            else:
                row["mean"] = float(vals[0])
                row["variance"] = max(0.0, r.sum_y2 / r.n_matched - vals[0] ** 2) if r.n_matched else np.nan
                row["sum_y"] = r.sum_y
                row["sum_y2"] = r.sum_y2
                row["exposure_mean"] = r.exposure_sum_y / r.n_seen if r.n_seen else np.nan
                row["mean_shift_vs_exposure"] = (
                    row["mean"] - row["exposure_mean"] if r.n_seen else np.nan)
                row["hist_counts"] = r.hist_counts.copy()
            rows.append(row)
        return pd.DataFrame(rows)

    def get_feature_importances(self):
        """Descriptive rule-frequency/coverage counts, NOT causal importance."""
        check_is_fitted(self, "rules_")
        counts = np.zeros(self.n_features_in_, dtype=np.float64)
        cover = np.zeros(self.n_features_in_, dtype=np.float64)
        for r in self.rules_:
            for f in set(c[0] for c in r.conditions):
                counts[f] += 1
                cover[f] += r.n_matched
        total = counts.sum()
        return pd.DataFrame({"feature": self.feature_names_in_, "rule_count": counts.astype(int),
                             "fraction": counts / total if total else counts,
                             "summed_rule_support": cover}).sort_values("rule_count", ascending=False)

    def prune_rules(self, X_cal, y_cal, X_eval, y_eval, *,
                    y2_cal=None, y2_eval=None,
                    max_rules_to_prune=100, tolerance=1e-8):
        """Greedy predicate simplification, respecting configured constraints.

        Re-estimates the modified rule on disjoint calibration observations.
        Retained rule identity is stable, but historical statistics are reset
        (conditions are no longer the same). Requires selection y2 if gated.
        """
        check_is_fitted(self, "rules_")
        X_cal, _ = self._prepare_X(X_cal, fitted=True)
        y_cal = self._prepare_y(y_cal, len(X_cal), fitted=True)
        y2_cal = self._prepare_y2(y2_cal, len(X_cal))
        X_eval, _ = self._prepare_X(X_eval, fitted=True)
        y_eval = self._prepare_y(y_eval, len(X_eval), fitted=True)
        y2_eval = self._prepare_y2(y2_eval, len(X_eval))
        self._require_y2_for_selection(y2_eval, y2_cal)
        if len(X_cal) < 2 or len(X_eval) < 2:
            raise ValueError("Nonempty calibration and validation sets required")
        baseline = self._baseline()
        num, den, masks = self._current_sums(X_eval, baseline)
        votes = self._current_votes(masks, baseline, len(X_eval))
        any_counts = self._current_any_counts(masks, len(X_eval))
        current_pred, current_labels = self._state_outputs(num, den, votes, baseline, any_counts=any_counts)
        loss = self._loss(y_eval, current_pred, current_labels)
        changes = []
        for rule in list(self.rules_)[:max_rules_to_prune]:
            if len(rule.conditions) <= 1:
                continue
            while len(rule.conditions) > 1:
                best = None
                for j in range(len(rule.conditions)):
                    cond = _canonical(rule.conditions[:j] + rule.conditions[j + 1:])
                    if not cond or cond in (self._signatures_ - {rule.conditions}):
                        continue
                    replacement = TwigRule(rule_id=rule.rule_id, conditions=cond,
                                           created_version=rule.created_version,
                                           last_gain=rule.last_gain)
                    self._observe_rule(replacement, X_cal, y_cal, y2=y2_cal)
                    if replacement.n_matched < self.min_support or not self._any_rule_eligible(replacement, baseline):
                        continue
                    old_m = masks[rule.rule_id]
                    new_m = self._mask(X_eval, cond)
                    rule_ok, rule_metrics = self._eval_constraints(
                        "rule", y_eval, y2_eval, mask=new_m)
                    if not rule_ok:
                        continue
                    tmp_num = (num - old_m[:, None] * self._rule_value(rule, baseline)
                               + new_m[:, None] * self._rule_value(replacement, baseline))
                    tmp_den = den - old_m.astype(float) + new_m.astype(float)
                    tmp_votes = None
                    if votes is not None:
                        tmp_votes = (votes - old_m[:, None] * self._vote_value(rule, baseline)
                                     + new_m[:, None] * self._vote_value(replacement, baseline))
                    tmp_any = (any_counts - old_m.astype(np.int32) + new_m.astype(np.int32)
                               if any_counts is not None else None)
                    trial_pred, trial_labels = self._state_outputs(tmp_num, tmp_den, tmp_votes, baseline, any_counts=tmp_any)
                    trial = self._loss(y_eval, trial_pred, trial_labels)
                    if trial > loss + tolerance:
                        continue
                    ens_ok, ens_metrics = self._eval_constraints(
                        "ensemble", y_eval, y2_eval,
                        predictions=trial_pred, predicted_labels=trial_labels,
                        before_predictions=current_pred, before_labels=current_labels)
                    if not ens_ok:
                        continue
                    if best is None or trial < best[0]:
                        replacement.acceptance_metrics = {**rule_metrics, **ens_metrics}
                        best = (trial, replacement, tmp_num, tmp_den, tmp_votes, tmp_any,
                                new_m, trial_pred, trial_labels)
                if best is None:
                    break
                (trial, replacement, num, den, votes, any_counts,
                 new_m, current_pred, current_labels) = best
                old_conditions = rule.conditions
                self._signatures_.remove(old_conditions)
                self._signatures_.add(replacement.conditions)
                for attr in ("conditions", "n_matched", "n_seen", "class_counts",
                             "exposure_class_counts", "exposure_sum_y", "exposure_sum_y2",
                             "sum_y", "sum_y2", "hist_counts", "secondary_n_seen",
                             "secondary_n_matched", "secondary_sum", "secondary_sum2",
                             "secondary_exposure_sum", "acceptance_metrics"):
                    setattr(rule, attr, getattr(replacement, attr))
                masks[rule.rule_id] = new_m
                loss = trial
                changes.append({"rule_id": rule.rule_id, "before": self._format_rule(old_conditions),
                                "after": self._format_rule(rule.conditions), "validation_loss": loss})
                self.events_.append({"version": self.model_version_ + 1,
                                     "event": "prune_condition", "rule_id": rule.rule_id,
                                     "old_conditions": old_conditions,
                                     "new_conditions": rule.conditions,
                                     "constraints": replacement.acceptance_metrics})
        if changes:
            self.model_version_ += 1
            self.temperature_ = 1.0
        self.validation_loss_ = loss
        return pd.DataFrame(changes)

    def prune_weak_rules(self, X_eval, y_eval, *, y2_eval=None,
                         tolerance=0.0, max_drops=None):
        """Drop entire rules only when loss and ensemble gates allow it."""
        check_is_fitted(self, "rules_")
        X, _ = self._prepare_X(X_eval, fitted=True)
        y = self._prepare_y(y_eval, len(X), fitted=True)
        y2 = self._prepare_y2(y2_eval, len(X))
        if y2 is None and any(c.target == "y2" for c in self._constraints_):
            raise ValueError("y2_eval is required for secondary ensemble constraints")
        baseline = self._baseline()
        num, den, masks = self._current_sums(X, baseline)
        votes = self._current_votes(masks, baseline, len(X))
        any_counts = self._current_any_counts(masks, len(X))
        current_pred, current_labels = self._state_outputs(num, den, votes, baseline, any_counts=any_counts)
        loss = self._loss(y, current_pred, current_labels)
        dropped = []
        for rule in sorted(list(self.rules_), key=lambda r: r.last_gain):
            if max_drops is not None and len(dropped) >= max_drops:
                break
            m = masks[rule.rule_id]
            trial_num = num - m[:, None] * self._rule_value(rule, baseline)
            trial_den = den - m.astype(float)
            trial_votes = (votes - m[:, None] * self._vote_value(rule, baseline)
                           if votes is not None else None)
            trial_any = (any_counts - m.astype(np.int32) if any_counts is not None else None)
            trial_pred, trial_labels = self._state_outputs(trial_num, trial_den, trial_votes, baseline, any_counts=trial_any)
            trial = self._loss(y, trial_pred, trial_labels)
            if trial > loss - tolerance:
                continue
            ens_ok, ens_metrics = self._eval_constraints(
                "ensemble", y, y2, predictions=trial_pred, predicted_labels=trial_labels,
                before_predictions=current_pred, before_labels=current_labels)
            if not ens_ok:
                continue
            self.rules_.remove(rule)
            self._signatures_.remove(rule.conditions)
            num, den, votes, any_counts, loss = trial_num, trial_den, trial_votes, trial_any, trial
            current_pred, current_labels = trial_pred, trial_labels
            dropped.append(rule.rule_id)
            self.events_.append({"version": self.model_version_ + 1,
                                 "event": "prune_rule", "rule_id": rule.rule_id,
                                 "constraints": ens_metrics})
        if dropped:
            self.model_version_ += 1
            self.temperature_ = 1.0
        self.validation_loss_ = loss
        return dropped


class TwigEnsembleClassifier(ClassifierMixin, _TwigBase):
    """Classification with probability, majority-vote or binary ANY aggregation."""
    def predict_proba(self, X, *, feature_names=None, return_audit_trail=False):
        """Return soft estimates, vote fractions, or ANY-mode hard one-hot decisions.

        In ANY mode these are deterministic 0/1 indicators, NOT calibrated
        event probabilities. Use predict() for the resulting policy decision.
        """
        check_is_fitted(self, "rules_")
        X, _ = self._prepare_X(X, feature_names=feature_names, fitted=True)
        proba = self._predict_chunks(X)
        if self.prediction_mode == "probability":
            proba = self._temperature_scale(proba)
        if return_audit_trail:
            _, audits = self.predict_with_audit(X, feature_names=list(self.feature_names_in_),
                                                 max_rows=max(100, len(X)))
            return proba, audits
        return proba

    def predict(self, X, *, feature_names=None, return_audit_trail=False):
        check_is_fitted(self, "rules_")
        X, _ = self._prepare_X(X, feature_names=feature_names, fitted=True)
        if return_audit_trail:
            prob, audits = self.predict_proba(X, feature_names=list(self.feature_names_in_),
                                              return_audit_trail=True)
            labels = (self._resolve_vote_ties(X, prob) if self.prediction_mode == "vote"
                      else self.classes_[np.argmax(prob, axis=1)])
            return labels, audits
        prob = self.predict_proba(X, feature_names=list(self.feature_names_in_))
        return (self._resolve_vote_ties(X, prob) if self.prediction_mode == "vote"
                else self.classes_[np.argmax(prob, axis=1)])

    def calibrate_probabilities(self, X, y):
        """Fit one scalar temperature on a NEW validation set (not test rows)."""
        if self.prediction_mode != "probability":
            raise ValueError("Hard voting and ANY predictions cannot be temperature-scaled; use prediction_mode='probability'")
        check_is_fitted(self, "rules_")
        X, _ = self._prepare_X(X, fitted=True)
        y = self._prepare_y(y, len(X), fitted=True)
        prob = self._predict_chunks(X)
        target = self._target_indices(y)
        def objective(temp):
            logits = np.log(np.clip(prob, 1e-15, 1)) / temp
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits)
            pp = ex / ex.sum(axis=1, keepdims=True)
            return float(-np.mean(np.log(np.clip(pp[np.arange(len(y)), target], 1e-15, 1))))
        result = minimize_scalar(objective, bounds=(0.25, 8.0), method="bounded")
        self.temperature_ = float(result.x)
        self.events_.append({"version": self.model_version_, "event": "temperature_fit",
                             "temperature": self.temperature_, "n_rows": len(X)})
        return self

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


class TwigEnsembleRegressor(RegressorMixin, _TwigBase):
    """Regression: each matched rule contributes its empirical mean target."""
    def predict(self, X, *, feature_names=None, return_audit_trail=False):
        check_is_fitted(self, "rules_")
        X, _ = self._prepare_X(X, feature_names=feature_names, fitted=True)
        pred = self._predict_chunks(X)[:, 0]
        if return_audit_trail:
            _, audits = self.predict_with_audit(X, feature_names=list(self.feature_names_in_),
                                                 max_rows=max(100, len(X)))
            return pred, audits
        return pred

    def score(self, X, y):
        return r2_score(y, self.predict(X))
