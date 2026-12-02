"""Measure the incremental value of pairwise press settings on unseen coupons."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.domain.numeric import matrix, number


FEATURES = ["dwell_s", "humidity", "stock_gsm"]


def evaluate(rows, params):
    features = matrix(rows, FEATURES)
    target = matrix(rows, ["peel_n"]).ravel()
    train, test = train_test_split(np.arange(len(rows)), test_size=0.25, random_state=21)
    transform = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    interaction = make_pipeline(StandardScaler(), transform, Ridge(alpha=params.ridge_alpha))
    linear = make_pipeline(StandardScaler(), Ridge(alpha=params.ridge_alpha))
    linear.fit(features[train], target[train])
    interaction.fit(features[train], target[train])
    prediction = interaction.predict(features[test])
    base_error = mean_absolute_error(target[test], linear.predict(features[test]))
    error = mean_absolute_error(target[test], prediction)
    return {
        "metrics": {"interaction_gain": number((base_error - error) / max(base_error, 1e-9)), "holdout_mae_n": number(error)},
        "diagnostics": {
            "linear_mae_n": number(base_error),
            "standardized_terms": dict(zip(transform.get_feature_names_out(FEATURES), map(number, interaction[-1].coef_))),
        },
        "records": [
            {"id": rows[idx]["id"], "estimated_peel_n": number(estimate), "actual_peel_n": number(target[idx]), "review": bool(estimate < 11)}
            for idx, estimate in zip(test, prediction)
        ],
    }
