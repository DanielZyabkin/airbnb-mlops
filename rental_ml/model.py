"""Пайплайн CatBoost и метрики на отложенных выборках."""

import numpy as np
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from rental_ml.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE


def make_preprocessor() -> ColumnTransformer:
    preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__missing__",
                    keep_empty_features=True,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


def make_regressor() -> TransformedTargetRegressor:
    model = CatBoostRegressor(
        cat_features=CATEGORICAL_FEATURES,
        loss_function="RMSE",
        iterations=800,
        depth=7,
        learning_rate=0.05,
        max_ctr_complexity=1,
        random_seed=RANDOM_STATE,
        thread_count=2,
        allow_writing_files=False,
        verbose=False,
    )
    return TransformedTargetRegressor(
        regressor=model,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def evaluate(y_train, y_test, predictions) -> dict[str, float]:
    baseline = np.full(len(y_test), np.median(y_train))
    return {
        "mae_gbp": float(mean_absolute_error(y_test, predictions)),
        "rmse_gbp": float(root_mean_squared_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "baseline_mae_gbp": float(mean_absolute_error(y_test, baseline)),
    }


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocess", make_preprocessor()),
        ("regressor", make_regressor()),
    ])
