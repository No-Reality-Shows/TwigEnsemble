import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.model_selection import train_test_split

from twig_ensemble import (TwigEnsembleClassifier, TwigEnsembleRegressor,
                           RuleConstraint, TwigRule, HAS_NUMBA)


@pytest.fixture(scope='module')
def classification_data():
    X, y = make_classification(n_samples=480, n_features=8, n_informative=5,
                               n_redundant=0, random_state=41)
    rng = np.random.default_rng(44)
    y2 = rng.uniform(20, 100, len(y)) * (1 + 5 * y)
    return X, y, y2


def test_vote_multiclass_iris():
    X, y = load_iris(return_X_y=True)
    for mode in ('probability', 'vote'):
        m = TwigEnsembleClassifier(max_iter=35, max_rules=40, random_state=17,
                                   prediction_mode=mode)
        m.fit(X, y)
        prob = m.predict_proba(X)
        assert prob.shape == (150, 3)
        np.testing.assert_allclose(prob.sum(axis=1), np.ones(len(X)), atol=1e-12)
        assert set(m.predict(X)).issubset({0, 1, 2})
        predictions, audits = m.predict_with_audit(X[:4])
        assert len(audits) == 4 and 'predicted_class' in audits[0]
        assert audits[0]['aggregation']
        assert np.array_equal(m.predict(X[:4]), [a['predicted_class'] for a in audits])
        assert np.all(np.isfinite(predictions))


def test_vote_tie_soft_breaker_and_fallback():
    m = TwigEnsembleClassifier(max_iter=0, smoothing=0, random_state=3,
                               prediction_mode='vote')
    m.partial_fit(np.array([[1.0], [1.2]]), np.array([0, 1]), classes=np.array([0, 1]))
    r1 = TwigRule('r1', ((0, 1, 0.), (0, 0, 2.)), 0, n_seen=20, n_matched=10,
                  class_counts=np.array([9., 1.]), exposure_class_counts=np.array([10., 10.]))
    r2 = TwigRule('r2', ((0, 1, 0.),), 0, n_seen=20, n_matched=10,
                  class_counts=np.array([2., 8.]), exposure_class_counts=np.array([10., 10.]))
    m.rules_ = [r1, r2]
    m._signatures_ = {r1.conditions, r2.conditions}
    x = np.array([[1.], [5.]])
    proba = m.predict_proba(x)
    np.testing.assert_allclose(proba[0], [0.5, 0.5])
    assert m.predict(x)[0] == 0  # soft mean of two rules favors 0
    assert m.predict(x)[1] == 1  # only r2 fires
    # no match falls back to the original balanced prior
    np.testing.assert_allclose(m.predict_proba(np.array([[-100.]], dtype=np.float32)), [[.5, .5]])


def test_gate_rules_single_and_multiple(classification_data):
    X, y, y2 = classification_data
    common = dict(max_iter=60, max_rules=70, random_state=5, min_support=4)
    base = TwigEnsembleClassifier(**common).fit(X, y)
    assert len(base.rules_) > 0
    strict = TwigEnsembleClassifier(**common, constraints=[
        RuleConstraint(name='impossible_precision', scope='rule', metric='precision',
                       positive_class=1, operator='>=', threshold=1.01)
    ], log_rejections=True)
    strict.fit(X, y)
    assert len(strict.rules_) == 0
    assert strict.constraint_rejections_['rule'] > 0
    assert any(e['event'] == 'reject' for e in strict.events_)
    gated = TwigEnsembleClassifier(**common, constraints=[
        {'name': 'support', 'scope': 'rule', 'metric': 'support', 'threshold': 5},
        {'name': 'precision', 'scope': 'rule', 'metric': 'precision', 'positive_class': 1, 'threshold': .70},
        {'name': 'loss', 'scope': 'rule', 'metric': 'mean', 'target': 'y2', 'threshold': 40},
        {'name': 'review_budget', 'scope': 'ensemble', 'metric': 'review_rate', 'positive_class': 1,
         'operator': '<=', 'threshold': .75},
        {'name': 'positive_capture', 'scope': 'ensemble', 'metric': 'captured_positive_value_rate',
         'positive_class': 1, 'target': 'y2', 'direction': 'maximize', 'min_delta': 0},
    ])
    gated.fit(X, y, y2=y2)
    assert gated._constraints_[4].scope == 'ensemble'
    for rule in gated.rules_:
        assert rule.secondary_n_matched > 0
        assert all(x['passed'] for x in rule.acceptance_metrics.values())
    rules = gated.get_model_rules()
    assert all(c in rules for c in ['y2_mean', 'acceptance_metrics', 'class_counts'])


def test_missing_secondary_target_fails(classification_data):
    X, y, _ = classification_data
    model = TwigEnsembleClassifier(max_iter=10, constraints=[
        {'name': 'secondary', 'scope': 'rule', 'target': 'y2', 'metric': 'mean',
         'threshold': 0.0}
    ])
    with pytest.raises(ValueError, match='y2'):
        model.fit(X, y)
    with pytest.raises(ValueError, match='y2'):
        model.fit(X, y, y2=np.ones(len(y)), X_eval=X[:30], y_eval=y[:30])


def test_secondary_partial_fit_stats(classification_data):
    X, y, y2 = classification_data
    m = TwigEnsembleClassifier(max_iter=30, max_rules=50, random_state=4)
    m.fit(X[:300], y[:300], y2=y2[:300])
    if not m.rules_:
        pytest.skip('No rules selected in stochastic training')
    old = m.rules_[0].secondary_n_seen
    m.partial_fit(X[300:330], y[300:330], y2=y2[300:330], discover=False)
    assert m.rules_[0].secondary_n_seen == old + 30
    old = m.rules_[0].secondary_n_seen
    m.calibrate(X[330:360], y[330:360])
    assert m.rules_[0].secondary_n_seen == old
    m.partial_fit(X[360:], y[360:], y2=y2[360:], discover=True)
    assert m._global_secondary_n_ >= 180  # calibration-only subset plus new update batches


def test_regression_secondary_constraint_and_updates():
    X, y = make_regression(n_samples=360, n_features=6, noise=10, random_state=2)
    y2 = 100 + X[:, 0] * 10
    args = dict(random_state=3, max_iter=35, max_rules=55)
    r0 = TwigEnsembleRegressor(**args).fit(X, y)
    assert len(r0.rules_) > 0
    r = TwigEnsembleRegressor(**args, constraints=[
        {'name': 'margin_mean', 'scope': 'rule', 'metric': 'mean', 'target': 'y2', 'threshold': 75},
        {'name': 'margin_selection', 'scope': 'ensemble', 'metric': 'selected_sum', 'target': 'y2',
         'decision_threshold': 0, 'min_delta': 0, 'direction': 'maximize'},
    ])
    r.fit(X, y, y2=y2)
    assert np.all(np.isfinite(r.predict(X[:12])))
    for rule in r.rules_:
        assert rule.secondary_n_matched > 0
    r.calibrate(X[:5], y[:5], y2=y2[:5])
    assert len(r.events_) > 0
    with pytest.raises(ValueError, match='categorical voting'):
        TwigEnsembleRegressor(prediction_mode='vote').fit(X, y)


def test_custom_metric_and_clone(classification_data):
    X, y, y2 = classification_data
    def mean_value(ctx):
        return float(np.mean(ctx['y2'][ctx['mask']])) if ctx['mask'].any() else np.nan
    m = TwigEnsembleClassifier(max_iter=25, random_state=12, constraints=[
        RuleConstraint('custom_mean', 'rule', mean_value, 'y2', threshold=20),
    ])
    assert clone(m).constraints[0].name == 'custom_mean'
    m.fit(X, y, y2=y2)
    assert all(rule.acceptance_metrics['custom_mean']['passed'] for rule in m.rules_)


def test_numba_vote_matches_numpy(classification_data):
    if not HAS_NUMBA:
        pytest.skip('Numba not installed')
    X, y, _ = classification_data
    m = TwigEnsembleClassifier(max_iter=35, random_state=13, prediction_mode='vote')
    m.fit(X, y)
    x = m._prepare_X(X[:31], fitted=True)[0]
    p_numpy = m.predict_proba(x)
    m.backend = 'numba'
    p_numba = m.predict_proba(x)
    np.testing.assert_allclose(p_numba, p_numpy, atol=1e-12)
    m.backend = 'numpy'


def test_pruning_constraints_requires_y2(classification_data):
    X, y, y2 = classification_data
    m = TwigEnsembleClassifier(max_iter=25, random_state=14,
        constraints=[RuleConstraint('value', 'rule', 'mean', 'y2', threshold=10)])
    m.fit(X[:350], y[:350], y2=y2[:350])
    with pytest.raises(ValueError, match='y2'):
        m.prune_rules(X[350:400], y[350:400], X[400:], y[400:])
    out = m.prune_rules(X[350:400], y[350:400], X[400:], y[400:],
                        y2_cal=y2[350:400], y2_eval=y2[400:], max_rules_to_prune=2)
    assert isinstance(out, pd.DataFrame)


def test_bad_config_and_unknown_label(classification_data):
    X, y, _ = classification_data
    with pytest.raises(ValueError, match='unique'):
        TwigEnsembleClassifier(constraints=[
            {'name':'a','threshold':5}, {'name':'a','threshold':6}
        ]).fit(X,y)
    with pytest.raises(ValueError, match='positive_class'):
        TwigEnsembleClassifier(max_iter=5, constraints=[
            RuleConstraint('precision', 'rule', 'precision', 'y', threshold=.8)
        ]).fit(*load_iris(return_X_y=True))


def test_external_y2_selection_and_partial_fit_missing_y2(classification_data):
    X, y, y2 = classification_data
    policy = [RuleConstraint('external', 'rule', 'mean', 'y2', threshold=25)]
    m = TwigEnsembleClassifier(max_iter=15, random_state=10, constraints=policy)
    m.fit(X[:320], y[:320], y2=y2[:320],
          X_eval=X[320:400], y_eval=y[320:400], y2_eval=y2[320:400])
    with pytest.raises(ValueError, match='y2'):
        m.partial_fit(X[400:], y[400:], discover=True)
    m.partial_fit(X[400:], y[400:], y2=y2[400:], discover=True)
    assert m._global_secondary_n_ > 0


def test_user_defined_ensemble_metric(classification_data):
    X, y, y2 = classification_data
    def expected_observed_amount(ctx):
        selected = ctx['predicted_labels'] == 1
        return float(ctx['y2'][selected].sum())
    policy = [RuleConstraint(name='utility_proxy', scope='ensemble', target='y2',
                             metric=expected_observed_amount, threshold=0.0,
                             direction='maximize', min_delta=0.0)]
    m = TwigEnsembleClassifier(max_iter=20, random_state=10, constraints=policy)
    m.fit(X, y, y2=y2)
    assert len(m.rules_) > 0
    assert all(r.acceptance_metrics['utility_proxy']['passed'] for r in m.rules_)
