import numpy as np
import pandas as pd

from uplift_loyalty.evaluation import qini_coefficient
from uplift_loyalty.models import get_model_registry


def make_strong_effect_data(n: int = 500):
    rng = np.random.default_rng(12)
    x = rng.normal(size=n)
    w = rng.binomial(1, 0.5, size=n)
    uplift = (x > 0).astype(float) * 0.45
    p = 0.05 + uplift * w
    y = rng.binomial(1, p)
    X = pd.DataFrame({"x": x})
    return X, y, w


def test_required_models_return_finite_scores_with_positive_qini():
    X, y, w = make_strong_effect_data()

    for name, model_cls in get_model_registry(required_only=True).items():
        model = model_cls(seed=13)
        model.fit(X, y, w)
        scores = model.predict_uplift(X)

        assert scores.shape == (len(X),), name
        assert np.isfinite(scores).all(), name
        if name not in {"random"}:
            assert qini_coefficient(y, w, scores) > 0, name
