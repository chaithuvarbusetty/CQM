"""
Data Generator Module
Generates synthetic classification and regression data for model training.
Supports sample sizes from 1000 to 3000 values.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression


def generate_classification_data(n_samples=1000, n_features=10, n_classes=2, random_state=42):
    """
    Generate synthetic classification data.

    Args:
        n_samples (int): Number of samples (1000-3000)
        n_features (int): Number of features
        n_classes (int): Number of target classes
        random_state (int): Random seed for reproducibility

    Returns:
        tuple: (X_df, y_series, feature_names)
    """
    n_samples = max(1000, min(3000, n_samples))

    n_informative = max(2, n_features // 2)
    n_redundant = max(1, n_features // 4)

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=random_state,
        flip_y=0.05
    )

    feature_names = [f"feature_{i+1}" for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="target")

    return X_df, y_series, feature_names


def generate_regression_data(n_samples=1000, n_features=10, noise=15.0, random_state=42):
    """
    Generate synthetic regression data.

    Args:
        n_samples (int): Number of samples (1000-3000)
        n_features (int): Number of features
        noise (float): Standard deviation of noise
        random_state (int): Random seed for reproducibility

    Returns:
        tuple: (X_df, y_series, feature_names)
    """
    n_samples = max(1000, min(3000, n_samples))

    n_informative = max(2, n_features // 2)

    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        noise=noise,
        random_state=random_state
    )

    feature_names = [f"feature_{i+1}" for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="target")

    return X_df, y_series, feature_names


def get_data_summary(X_df, y_series):
    """
    Get a summary of the generated dataset.

    Returns:
        dict: Dataset summary with shape, feature stats, and target distribution.
    """
    summary = {
        "n_samples": int(X_df.shape[0]),
        "n_features": int(X_df.shape[1]),
        "feature_names": list(X_df.columns),
        "feature_stats": {
            "mean": X_df.mean().to_dict(),
            "std": X_df.std().to_dict(),
            "min": X_df.min().to_dict(),
            "max": X_df.max().to_dict(),
        },
        "target_unique_values": int(y_series.nunique()),
        "target_distribution": y_series.value_counts().to_dict(),
    }
    return summary
