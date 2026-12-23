"""ANY-mode regression and selection tests, covering both prediction and training."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.metrics import f1_score

from twig_ensemble import (TwigEnsembleClassifier, TwigEnsembleRegressor,
                           TwigRule, RuleConstraint, HAS_NUMBA)


def make_or_data(n=650, seed=14):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5)).astype(np.float32)
    # Two complementary positive regions; independent noise / distractors.
    y = ((X[:, 0] > 1.25) | (X[:, 1] < -1.30)).astype(int)
    y2 = 20 + 100 * y + rng.uniform(0, 30, size=n)
    return X, y, y2


def fixed_rule_model(positive_class=1):
    m = TwigEnsembleClassifier(prediction_mode="any", positive_class=positive_class,
                               smoothing=0, max_iter=0)
    y = np.asarray([0, 1, 0, 1, 0, 1])
    m.partial_fit(np.arange(6).reshape(-1,1), y, classes=[0, 1])
    # Two positive-associated rules which fire on disjoint feature intervals
    a = TwigRule('a', ((0, 1, 1.0), (0, 0, 2.0)), 0, n_seen=6, n_matched=2,
                 class_counts=np.array([0.,2.]), exposure_class_counts=np.array([3.,3.]))
    b = TwigRule('b', ((0, 1, 4.0),), 0, n_seen=6, n_matched=1,
                 class_counts=np.array([0.,1.]), exposure_class_counts=np.array([3.,3.]))
    m.rules_ = [a,b]
    m._signatures_ = {a.conditions, b.conditions}
    return m


def test_any_or_semantics_no_matches_and_audit():
    m = fixed_rule_model()
    X = np.asarray([[0.], [1.5], [3.], [5.]])
    expected = np.array([0,1,0,1])
    np.testing.assert_array_equal(m.predict(X), expected)
    np.testing.assert_array_equal(m.predict_proba(X), np.eye(2)[expected])
    pred, audit = m.predict_with_audit(X)
    np.testing.assert_array_equal(pred, np.eye(2)[expected])
    assert [len(a['triggered_rules']) for a in audit] == [0, 1, 0, 1]
    assert all(a['positive_class'] == 1 for a in audit)
    assert audit[0]['aggregation'].startswith('Boolean OR')


def test_any_positive_class_zero_and_zero_rules():
    m = TwigEnsembleClassifier(prediction_mode='any', positive_class=0, max_iter=0)
    m.partial_fit([[0], [1]], [0, 1], classes=[0,1])
    np.testing.assert_array_equal(m.predict([[-100], [10]]), [1,1])
    np.testing.assert_array_equal(m.predict_proba([[4.]]), [[0.,1.]])
    a = TwigRule('a', ((0, 1, 1.0),), 0, n_seen=10, n_matched=3,
                 class_counts=np.array([3., 0.]), exposure_class_counts=np.array([5., 5.]))
    m.rules_ = [a]; m._signatures_ = {a.conditions}
    np.testing.assert_array_equal(m.predict([[2], [0]]), [0,1])
    np.testing.assert_array_equal(m.predict_proba([[2], [0]]), [[1.,0.],[0.,1.]])
    assert m._class_of_interest(RuleConstraint('c', 'rule', 'precision', threshold=.5)) == 0


def test_any_rejects_multiclass_regression_and_log_loss():
    Xi, yi = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match='exactly two'):
        TwigEnsembleClassifier(prediction_mode='any').fit(Xi, yi)
    X, y, _ = make_or_data()
    with pytest.raises(ValueError, match='categorical voting or ANY'):
        TwigEnsembleRegressor(prediction_mode='any').fit(X, y)
    with pytest.raises(ValueError, match='log_loss'):
        TwigEnsembleClassifier(prediction_mode='any', selection_metric='log_loss').fit(X, y)
    with pytest.raises(ValueError, match='positive_class'):
        TwigEnsembleClassifier(prediction_mode='any', positive_class=99).fit(X,y)


def test_any_fits_compact_rules_and_selects_using_or():
    X,y,_ = make_or_data()
    X_train,X_test,y_train,y_test = X[:480], X[480:], y[:480], y[480:]
    m = TwigEnsembleClassifier(prediction_mode='any', max_iter=100, max_rules=15,
                               random_state=16, max_depth=3, max_batch_size=256,
                               max_batch_features=.80, min_support=4)
    m.fit(X_train, y_train)
    assert 0 < len(m.rules_) <= 15
    assert m._resolved_metric() == 'f1'
    assert all(m._any_rule_eligible(r, m._baseline()) for r in m.rules_)
    p = m.predict_proba(X_test)
    assert set(np.unique(p)).issubset({0,1})
    np.testing.assert_allclose(p.sum(axis=1), 1)
    triggered = np.zeros(len(X_test), dtype=bool)
    for rule in m.rules_:
        triggered |= m._mask(X_test, rule.conditions)
    np.testing.assert_array_equal(m.predict(X_test), triggered.astype(int))
    assert f1_score(y_test, m.predict(X_test)) > 0.5
    assert np.isfinite(m.validation_loss_)
    assert all(e['prediction_mode'] == 'any' for e in m.events_ if e['event'] == 'add')
    assert 'any_positive_lift' in m.get_model_rules()
    assert clone(m).prediction_mode == 'any'


def test_any_works_with_rule_ensemble_y2_constraints_and_updates():
    X,y,y2 = make_or_data(850)
    gates = [
        RuleConstraint('precision', scope='rule', metric='precision', threshold=.6),
        RuleConstraint('minimum_value', scope='rule', target='y2', metric='mean', threshold=65),
        RuleConstraint('false_positive_budget', scope='ensemble', metric='false_positive_rate',
                       operator='<=', threshold=.25),
        RuleConstraint('loss_capture', scope='ensemble', target='y2', metric='captured_positive_value_rate',
                       direction='maximize', min_delta=0),
    ]
    m = TwigEnsembleClassifier(prediction_mode='any', constraints=gates, max_iter=100,
                               max_rules=25, max_depth=3, random_state=18,
                               max_batch_features=.8)
    m.fit(X[:650], y[:650], y2=y2[:650])
    assert len(m.rules_) > 0
    assert all(all(v['passed'] for v in r.acceptance_metrics.values()) for r in m.rules_)
    before = m.n_samples_seen_
    m.partial_fit(X[650:700], y[650:700], y2=y2[650:700], discover=False)
    assert m.n_samples_seen_ > before
    assert set(np.unique(m.predict_proba(X[700:]))) <= {0., 1.}
    # Rule pruning and whole-rule removal must use exactly the same OR semantics.
    m.prune_rules(X[700:750], y[700:750], X[750:800], y[750:800],
                  y2_cal=y2[700:750], y2_eval=y2[750:800], max_rules_to_prune=4)
    m.prune_weak_rules(X[800:], y[800:], y2_eval=y2[800:])
    manual = np.zeros(len(X[800:]), bool)
    for rule in m.rules_:
        manual |= m._mask(X[800:], rule.conditions)
    np.testing.assert_array_equal(m.predict(X[800:]), manual.astype(int))


def test_any_numba_backend_consistency():
    if not HAS_NUMBA:
        pytest.skip('Numba unavailable')
    m = fixed_rule_model()
    X = np.asarray([[0],[1.5],[3],[5],[10]], dtype=np.float32)
    numpy_pred = m.predict_proba(X)
    m.backend = 'numba'
    np.testing.assert_array_equal(m.predict_proba(X), numpy_pred)
    np.testing.assert_array_equal(m.predict(X), [0,1,0,1,1])
