"""Предобработка, регрессор и метрики на отложенной выборке."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from rental_ml.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", "passthrough", NUMERIC_FEATURES),
        (
            "categorical",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
                max_categories=128,
            ),
            CATEGORICAL_FEATURES,
        ),
    ])


def make_regressor() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.08,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=False,
        categorical_features=[False] * len(NUMERIC_FEATURES)
        + [True] * len(CATEGORICAL_FEATURES),
        random_state=RANDOM_STATE,
    )


def evaluate(y_train, y_test, predictions) -> dict[str, float]:
    baseline = DummyRegressor(strategy="median").fit(
        np.zeros((len(y_train), 1)), y_train
    )
    return {
        "mae_gbp": float(mean_absolute_error(y_test, predictions)),
        "rmse_gbp": float(root_mean_squared_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "baseline_mae_gbp": float(mean_absolute_error(
            y_test, baseline.predict(np.zeros((len(y_test), 1)))
        )),
    }


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocess", make_preprocessor()),
        ("regressor", make_regressor()),
    ])
