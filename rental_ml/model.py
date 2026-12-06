"""Пайплайны CatBoost и случайного леса и выбор модели по валидации."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from rental_ml.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, RANDOM_STATE, TARGET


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
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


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


def build_random_forest_pipeline() -> Pipeline:
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), NUMERIC_FEATURES),
        (
            "categorical",
            Pipeline([
                (
                    "missing",
                    SimpleImputer(
                        strategy="constant", fill_value="__missing__", keep_empty_features=True,
                    ),
                ),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            CATEGORICAL_FEATURES,
        ),
    ])
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=3,
        max_features=0.85,
        random_state=RANDOM_STATE,
        n_jobs=2,
    )
    return Pipeline([
        ("preprocess", preprocess),
        (
            "regressor",
            TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1),
        ),
    ])


def evaluate_models(
    pipelines: dict[str, Pipeline], y_train: pd.Series, split: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    return {
        name: evaluate(y_train, split[TARGET], pipeline.predict(split[FEATURES]))
        for name, pipeline in pipelines.items()
    }


def select_model(train: pd.DataFrame, validation: pd.DataFrame):
    pipelines = {
        "CatBoost": build_pipeline(),
        "Random Forest": build_random_forest_pipeline(),
    }
    for pipeline in pipelines.values():
        pipeline.fit(train[FEATURES], train[TARGET])

    scores = evaluate_models(pipelines, train[TARGET], validation)
    winner = min(scores, key=lambda name: scores[name]["mae_gbp"])
    return winner, pipelines, scores
