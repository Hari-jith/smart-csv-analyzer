"""Machine Learning Module for Smart CSV Analyzer.

Provides zero-leakage scikit-learn pipelines for automated problem type detection
(Regression vs Classification), train-test splitting, preprocessing,
model training, evaluation metrics, and diagnostic plots.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def detect_problem_type(df: pd.DataFrame, target_column: str) -> str:
    """Automatically detect whether the task is 'regression' or 'classification'.

    Rules:
    - If target column has non-numeric dtype (object, category, bool, string) -> 'classification'.
    - If numeric and unique count <= 15 (e.g. 0/1 binary, survey scales) -> 'classification'.
    - If numeric and unique count > 15 -> 'regression'.

    Args:
        df: Input DataFrame.
        target_column: Name of the dependent variable.

    Returns:
        'regression' or 'classification'.
    """
    target = df[target_column].dropna()
    is_numeric = pd.api.types.is_numeric_dtype(target)
    unique_count = target.nunique()

    if not is_numeric:
        return "classification"
    if unique_count <= 15:
        return "classification"
    return "regression"


def get_available_models(problem_type: str) -> List[str]:
    """Return the list of available model names based on problem type."""
    if problem_type == "regression":
        return ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor"]
    return ["Logistic Regression", "Decision Tree Classifier", "Random Forest Classifier"]


def build_preprocessor(
    X_train: pd.DataFrame,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Construct a ColumnTransformer fitted strictly on training data.

    Numerical pipeline: SimpleImputer(median) -> StandardScaler()
    Categorical pipeline: SimpleImputer(most_frequent) -> OneHotEncoder(ignore)

    Args:
        X_train: Training features DataFrame.

    Returns:
        Tuple of (preprocessor_transformer, num_cols, cat_cols).
    """
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    transformers = []
    if num_cols:
        num_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, num_cols, cat_cols


def instantiate_model(model_name: str, random_state: int = 42, **kwargs: Any) -> Any:
    """Instantiate a model estimator from its display name."""
    if model_name == "Linear Regression":
        return LinearRegression()
    elif model_name == "Decision Tree Regressor":
        max_depth = kwargs.get("max_depth", None)
        return DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    elif model_name == "Random Forest Regressor":
        n_estimators = kwargs.get("n_estimators", 100)
        max_depth = kwargs.get("max_depth", None)
        return RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
        )
    elif model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    elif model_name == "Decision Tree Classifier":
        max_depth = kwargs.get("max_depth", None)
        return DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    elif model_name == "Random Forest Classifier":
        n_estimators = kwargs.get("n_estimators", 100)
        max_depth = kwargs.get("max_depth", None)
        return RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
        )
    else:
        raise ValueError(f"Unsupported model: '{model_name}'")


def train_and_evaluate(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: Optional[List[str]] = None,
    model_name: str = "Random Forest Regressor",
    test_size: float = 0.2,
    random_state: int = 42,
    **model_kwargs: Any,
) -> Dict[str, Any]:
    """Train a machine learning pipeline and evaluate performance with zero data leakage.

    Args:
        df: Input DataFrame.
        target_column: Target variable name.
        feature_columns: Subset of features (defaults to all other columns).
        model_name: Name of algorithm to train.
        test_size: Fraction of samples reserved for testing (0.1 to 0.4).
        random_state: Seed for reproducibility.
        **model_kwargs: Hyperparameters passed to estimator.

    Returns:
        Dictionary with model, metrics, diagnostic figures, and predictions preview.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    # Drop samples where target is null
    clean_df = df.dropna(subset=[target_column]).copy()
    if len(clean_df) < 10:
        raise ValueError("Dataset has fewer than 10 valid target samples to train on.")

    # Select features
    if not feature_columns:
        feature_columns = [c for c in clean_df.columns if c != target_column]
    else:
        feature_columns = [c for c in feature_columns if c != target_column and c in clean_df.columns]

    if not feature_columns:
        raise ValueError("At least one predictor feature is required to train a model.")

    X = clean_df[feature_columns]
    y = clean_df[target_column]

    problem_type = detect_problem_type(clean_df, target_column)

    # Train / Test Split
    stratify = y if problem_type == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    # Preprocessing pipeline
    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    estimator = instantiate_model(model_name, random_state=random_state, **model_kwargs)

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )

    # Fit pipeline ONLY on training set
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    results: Dict[str, Any] = {
        "problem_type": problem_type,
        "model_name": model_name,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "target_column": target_column,
        "feature_columns": feature_columns,
    }

    if problem_type == "regression":
        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))

        results["metrics"] = {
            "MAE": round(mae, 4),
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "R2_Score": round(r2, 4),
        }

        # Actual vs Predicted Plot
        pred_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
        fig_pred = px.scatter(
            pred_df,
            x="Actual",
            y="Predicted",
            title=f"Actual vs. Predicted ({model_name}) - R²: {r2:.3f}",
            opacity=0.8,
        )
        min_v = min(pred_df["Actual"].min(), pred_df["Predicted"].min())
        max_v = max(pred_df["Actual"].max(), pred_df["Predicted"].max())
        fig_pred.add_shape(
            type="line",
            line=dict(dash="dash", color="#EF4444"),
            x0=min_v,
            y0=min_v,
            x1=max_v,
            y1=max_v,
        )
        results["diagnostic_chart"] = fig_pred
        results["predictions_preview"] = pred_df.head(10).reset_index(drop=True)

    else:
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        labels = sorted(list(set(y_test.unique()) | set(pd.Series(y_pred).unique())))
        cm = confusion_matrix(y_test, y_pred, labels=labels)

        results["metrics"] = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
        }

        # Confusion Matrix Heatmap
        cm_df = pd.DataFrame(cm, index=[str(l) for l in labels], columns=[str(l) for l in labels])
        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
            title=f"Confusion Matrix ({model_name}) - Accuracy: {acc * 100:.1f}%",
        )
        results["diagnostic_chart"] = fig_cm
        pred_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
        results["predictions_preview"] = pred_df.head(10).reset_index(drop=True)

    # Feature Importances if available
    fitted_model = pipeline.named_steps["model"]
    feature_names = []
    try:
        fitted_preprocessor = pipeline.named_steps["preprocessor"]
        if hasattr(fitted_preprocessor, "get_feature_names_out"):
            feature_names = [
                f.replace("num__", "").replace("cat__", "")
                for f in fitted_preprocessor.get_feature_names_out()
            ]
    except Exception:
        feature_names = feature_columns

    importances = None
    if hasattr(fitted_model, "feature_importances_"):
        importances = fitted_model.feature_importances_
    elif hasattr(fitted_model, "coef_"):
        coef = fitted_model.coef_
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if importances is not None and len(feature_names) == len(importances):
        imp_df = (
            pd.DataFrame({"Feature": feature_names, "Importance": importances})
            .sort_values(by="Importance", ascending=False)
            .head(15)
        )
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top Feature Importances / Coefficients",
            color="Importance",
            color_continuous_scale="Tealgrn",
        )
        fig_imp.update_layout(yaxis=dict(autorange="reversed"), height=420)
        results["importance_chart"] = fig_imp
        results["feature_importances"] = imp_df
    else:
        results["importance_chart"] = None
        results["feature_importances"] = None

    results["pipeline"] = pipeline
    return results
