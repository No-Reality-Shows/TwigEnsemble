"""Public imports, metadata and persistence round trips from the package."""
from importlib.metadata import version
import pickle

import numpy as np
from sklearn.base import clone
from twig_ensemble import (
    __version__, HAS_NUMBA, RuleConstraint,
    TwigEnsembleClassifier, TwigEnsembleRegressor, TwigRule,
)


def test_public_package_exports_and_version():
    assert __version__ == version("twig-ensemble")
    assert isinstance(HAS_NUMBA, bool)
    assert TwigRule.__name__ == "TwigRule"
    model = TwigEnsembleClassifier(constraints=[
        RuleConstraint("coverage", scope="rule", metric="support", threshold=3)
    ])
    assert clone(model).get_params() == model.get_params()


def test_classifier_pickle_roundtrip():
    X = np.arange(40, dtype=float).reshape(-1, 1)
    y = (X[:, 0] >= 20).astype(int)
    model = TwigEnsembleClassifier(max_iter=10, random_state=12).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    np.testing.assert_allclose(restored.predict_proba(X), model.predict_proba(X))


def test_regressor_pickle_roundtrip():
    X = np.arange(40, dtype=float).reshape(-1, 1)
    y = X[:, 0] ** 2
    model = TwigEnsembleRegressor(max_iter=10, random_state=12).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(X), model.predict(X))
