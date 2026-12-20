"""Unit tests for the machine learning module."""

import numpy as np
import pandas as pd
import pytest

from modules.ml_models import (
    detect_problem_type,
    get_available_models,
    train_and_evaluate,
)


@pytest.fixture
def regression_sample_df():
    """Create a sample dataset for regression testing."""
    np.random.seed(42)
    n = 100
    experience = np.random.uniform(1, 15, size=n)
    education = np.random.choice(["Bachelor", "Master", "PhD"], size=n)
    # Target salary is continuous
    salary = 30000 + (experience * 5000) + np.random.normal(0, 3000, size=n)

    # Inject some missing values in features
    experience_with_na = experience.copy()
    experience_with_na[5] = np.nan

    return pd.DataFrame(
        {
            "experience": experience_with_na,
            "education": education,
            "salary": salary,
        }
    )


@pytest.fixture
def classification_sample_df():
    """Create a sample dataset for classification testing."""
    np.random.seed(42)
    n = 100
    age = np.random.uniform(18, 65, size=n)
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], size=n)
    # Target churn is binary
    churn = np.where(age > 40, "Yes", "No")

    return pd.DataFrame(
        {
            "age": age,
            "contract": contract,
            "churn": churn,
        }
    )


def test_detect_problem_type(regression_sample_df, classification_sample_df):
    """Verify problem type detection."""
    assert detect_problem_type(regression_sample_df, "salary") == "regression"
    assert detect_problem_type(classification_sample_df, "churn") == "classification"


def test_get_available_models():
    """Verify supported models list."""
    reg_models = get_available_models("regression")
    assert "Linear Regression" in reg_models
    assert "Random Forest Regressor" in reg_models

    clf_models = get_available_models("classification")
    assert "Logistic Regression" in clf_models
    assert "Random Forest Classifier" in clf_models


def test_regression_pipeline(regression_sample_df):
    """Verify regression training, prediction, and metric computation."""
    for model_name in ["Linear Regression", "Random Forest Regressor"]:
        res = train_and_evaluate(
            df=regression_sample_df,
            target_column="salary",
            model_name=model_name,
            test_size=0.2,
            random_state=42,
        )

        assert res["problem_type"] == "regression"
        assert "MAE" in res["metrics"]
        assert "MSE" in res["metrics"]
        assert "RMSE" in res["metrics"]
        assert "R2_Score" in res["metrics"]
        assert res["diagnostic_chart"] is not None
        assert len(res["predictions_preview"]) > 0


def test_classification_pipeline(classification_sample_df):
    """Verify classification training, prediction, and metric computation."""
    for model_name in ["Logistic Regression", "Decision Tree Classifier"]:
        res = train_and_evaluate(
            df=classification_sample_df,
            target_column="churn",
            model_name=model_name,
            test_size=0.2,
            random_state=42,
        )

        assert res["problem_type"] == "classification"
        assert "Accuracy" in res["metrics"]
        assert "Precision" in res["metrics"]
        assert "Recall" in res["metrics"]
        assert "F1_Score" in res["metrics"]
        assert res["diagnostic_chart"] is not None
        assert len(res["predictions_preview"]) > 0
