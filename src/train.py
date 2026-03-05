from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainArtifacts:
    metrics: dict
    best_model: Pipeline
    top_features: pd.Series


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Intermediate-level feature engineering: add a few useful interactions."""
    out = df.copy()
    out["RM_SQ"] = out["RM"] ** 2
    out["CRIM_LOG"] = np.log1p(out["CRIM"])
    out["LSTAT_SQ"] = out["LSTAT"] ** 2
    out["NOX_RM"] = out["NOX"] * out["RM"]
    out["PTRATIO_LSTAT"] = out["PTRATIO"] * out["LSTAT"]
    return out


def build_preprocessor(numeric_features: list[str], scale: bool) -> ColumnTransformer:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[("num", Pipeline(steps), numeric_features)],
        remainder="drop",
    )


def plot_feature_importance(top_features: pd.Series, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    top_features.sort_values().plot(kind="barh", color="#1f77b4")
    plt.title("Top 5 Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def train_project(df: pd.DataFrame, model_output: Path, figure_output: Path, random_state: int = 42) -> TrainArtifacts:
    df = engineer_features(df)

    target = "MEDV"
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)

    # Baseline model: Linear Regression
    lr_pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(numeric_features, scale=True)),
            ("select", SelectKBest(score_func=f_regression, k=min(12, len(numeric_features)))),
            ("model", LinearRegression()),
        ]
    )
    lr_pipeline.fit(X_train, y_train)
    lr_pred = lr_pipeline.predict(X_test)

    # Main model: Random Forest with light tuning
    rf_pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(numeric_features, scale=False)),
            ("select", SelectKBest(score_func=f_regression, k=min(14, len(numeric_features)))),
            ("model", RandomForestRegressor(random_state=random_state, n_jobs=1)),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10],
        "model__min_samples_split": [2, 5],
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    grid = GridSearchCV(rf_pipeline, param_grid=param_grid, scoring="r2", cv=cv, n_jobs=1)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    rf_pred = best_rf.predict(X_test)

    cv_scores = cross_val_score(best_rf, X_train, y_train, scoring="r2", cv=cv, n_jobs=1)

    selected_mask = best_rf.named_steps["select"].get_support()
    selected_features = [f for f, keep in zip(numeric_features, selected_mask) if keep]
    importances = best_rf.named_steps["model"].feature_importances_
    importance_series = pd.Series(importances, index=selected_features)
    top5 = importance_series.sort_values(ascending=False).head(5)

    metrics = {
        "linear_regression_r2": float(r2_score(y_test, lr_pred)),
        "random_forest_r2": float(r2_score(y_test, rf_pred)),
        "linear_regression_mae": float(mean_absolute_error(y_test, lr_pred)),
        "random_forest_mae": float(mean_absolute_error(y_test, rf_pred)),
        "cv_r2_mean": float(cv_scores.mean()),
        "cv_r2_std": float(cv_scores.std()),
        "best_params": grid.best_params_,
    }

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_rf, model_output)
    plot_feature_importance(top5, figure_output)

    return TrainArtifacts(metrics=metrics, best_model=best_rf, top_features=top5)
