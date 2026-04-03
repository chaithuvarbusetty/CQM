"""
Fraud detection training and inference utilities.

This module provides a production-style tabular pipeline:
- robust preprocessing (missing value handling + optional categorical encoding)
- stratified train/validation/test split
- threshold tuning on validation probabilities
- artifact persistence with model metadata and test metrics
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

FRAUD_ALGORITHMS = {
    "random_forest": {
        "name": "Fraud Random Forest",
        "factory": lambda: RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    },
    "logistic_regression": {
        "name": "Fraud Logistic Regression",
        "factory": lambda: LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=42,
        ),
    },
}


def _validate_dataset(df: pd.DataFrame, target_column: str) -> None:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset")
    if df[target_column].nunique() != 2:
        raise ValueError("Fraud training currently supports binary classification only")


def _build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )

    feature_order = numeric_cols + categorical_cols
    return preprocessor, feature_order


def _select_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    best_threshold = 0.5
    best_f1 = -1.0

    # Tune threshold in a narrow, practical range for fraud use cases.
    for threshold in np.linspace(0.1, 0.9, 81):
        preds = (y_proba >= threshold).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, float(best_f1)


def _compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> Dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "positive_rate": round(float(np.mean(y_true)), 6),
    }


def _extract_original_feature(transformed_name: str, feature_order: List[str]) -> str:
    clean_name = transformed_name.split("__", 1)[-1]
    for feature in feature_order:
        if clean_name == feature or clean_name.startswith(f"{feature}_"):
            return feature
    return clean_name


def _global_feature_importance(pipeline: Pipeline, feature_order: List[str], top_k: int = 20) -> List[Dict]:
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed_names = preprocessor.get_feature_names_out().tolist()

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        coef = coef[0] if coef.ndim > 1 else coef
        importances = np.abs(coef.astype(float))
    else:
        importances = np.zeros(len(transformed_names), dtype=float)

    grouped: Dict[str, float] = {}
    for name, score in zip(transformed_names, importances):
        original_feature = _extract_original_feature(name, feature_order)
        grouped[original_feature] = grouped.get(original_feature, 0.0) + float(score)

    ranked = sorted(grouped.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        {"feature": feature, "importance": round(float(score), 6)}
        for feature, score in ranked
    ]


def _top_risk_contributors(
    pipeline: Pipeline,
    X_input: pd.DataFrame,
    feature_order: List[str],
    top_n: int = 5,
) -> List[List[Dict]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed = preprocessor.transform(X_input)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    transformed_names = preprocessor.get_feature_names_out().tolist()

    if hasattr(model, "coef_"):
        weights = np.asarray(model.coef_)
        weights = weights[0] if weights.ndim > 1 else weights
        contribution_matrix = transformed * weights
    elif hasattr(model, "feature_importances_"):
        weights = np.asarray(model.feature_importances_)
        contribution_matrix = np.abs(transformed) * weights
    else:
        contribution_matrix = np.zeros_like(transformed)

    all_rows: List[List[Dict]] = []
    for row in contribution_matrix:
        order = np.argsort(np.abs(row))[::-1][:top_n]
        contributors: List[Dict] = []
        for idx in order:
            transformed_feature = transformed_names[idx]
            original_feature = _extract_original_feature(transformed_feature, feature_order)
            contributors.append(
                {
                    "feature": original_feature,
                    "transformed_feature": transformed_feature,
                    "contribution": round(float(row[idx]), 6),
                }
            )
        all_rows.append(contributors)

    return all_rows


def _cross_validate_algorithm(
    X: pd.DataFrame,
    y: pd.Series,
    algorithm: str,
    cv_folds: int,
) -> Dict:
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    folds: List[Dict] = []

    for fold_index, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        preprocessor, feature_order = _build_preprocessor(X_train)
        model = FRAUD_ALGORITHMS[algorithm]["factory"]()
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipeline.fit(X_train, y_train)

        val_proba = pipeline.predict_proba(X_val)[:, 1]
        threshold, _ = _select_threshold(y_val.values, val_proba)
        fold_metrics = _compute_metrics(y_val.values, val_proba, threshold)
        fold_metrics["fold"] = fold_index
        folds.append(fold_metrics)

    summary_keys = ["roc_auc", "pr_auc", "precision", "recall", "f1_score", "accuracy"]
    summary = {
        f"{k}_mean": round(float(np.mean([f[k] for f in folds])), 4)
        for k in summary_keys
    }
    summary.update(
        {
            f"{k}_std": round(float(np.std([f[k] for f in folds])), 4)
            for k in summary_keys
        }
    )

    return {
        "algorithm": algorithm,
        "model_name": FRAUD_ALGORITHMS[algorithm]["name"],
        "cv_folds": cv_folds,
        "summary": summary,
        "folds": folds,
    }


def generate_model_comparison_report(
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
) -> Dict:
    comparisons = [_cross_validate_algorithm(X, y, algorithm, cv_folds) for algorithm in FRAUD_ALGORITHMS]
    comparisons.sort(
        key=lambda item: (
            item["summary"].get("pr_auc_mean", 0.0),
            item["summary"].get("f1_score_mean", 0.0),
        ),
        reverse=True,
    )

    best = comparisons[0] if comparisons else None
    return {
        "metric": "pr_auc_mean",
        "cv_folds": cv_folds,
        "best_algorithm": best["algorithm"] if best else None,
        "best_model_name": best["model_name"] if best else None,
        "rows": comparisons,
    }


def train_fraud_model_from_csv(
    csv_path: str,
    algorithm: str = "random_forest",
    target_column: str = "Class",
    test_size: float = 0.2,
    validation_size: float = 0.2,
    cv_folds: int = 5,
    run_comparison: bool = True,
    auto_select_best: bool = False,
    filename: Optional[str] = None,
) -> Dict:
    if algorithm not in FRAUD_ALGORITHMS:
        raise ValueError(f"Unknown fraud algorithm '{algorithm}'. Options: {list(FRAUD_ALGORITHMS.keys())}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at '{csv_path}'")

    df = pd.read_csv(csv_path)
    _validate_dataset(df, target_column)

    y = df[target_column].astype(int)
    X = df.drop(columns=[target_column])

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=validation_size,
        random_state=42,
        stratify=y_train_full,
    )

    comparison_report = None
    selected_algorithm = algorithm
    if run_comparison:
        comparison_report = generate_model_comparison_report(X_train_full, y_train_full, cv_folds=cv_folds)
        if auto_select_best and comparison_report.get("best_algorithm"):
            selected_algorithm = comparison_report["best_algorithm"]

    preprocessor, feature_order = _build_preprocessor(X_train)
    model = FRAUD_ALGORITHMS[selected_algorithm]["factory"]()

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    start_time = time.time()
    pipeline.fit(X_train, y_train)
    training_time = time.time() - start_time

    val_proba = pipeline.predict_proba(X_val)[:, 1]
    threshold, val_best_f1 = _select_threshold(y_val.values, val_proba)

    test_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = _compute_metrics(y_test.values, test_proba, threshold)
    metrics["validation_best_f1"] = round(val_best_f1, 4)

    feature_importance = _global_feature_importance(pipeline, feature_order)

    os.makedirs(MODELS_DIR, exist_ok=True)
    if filename is None:
        filename = f"fraud_{selected_algorithm}_{int(time.time())}"
    filepath = os.path.join(MODELS_DIR, f"{filename}.pkl")

    artifact = {
        "model": pipeline,
        "pipeline": pipeline,
        "model_type": "fraud_detection",
        "task_type": "classification",
        "algorithm": selected_algorithm,
        "model_name": FRAUD_ALGORITHMS[selected_algorithm]["name"],
        "target_column": target_column,
        "feature_order": feature_order,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "comparison_report": comparison_report,
        "training_time": round(training_time, 4),
        "n_train_samples": int(len(X_train)),
        "n_validation_samples": int(len(X_val)),
        "n_test_samples": int(len(X_test)),
        "n_features": int(X.shape[1]),
        "cv_folds": cv_folds,
        "run_comparison": run_comparison,
        "data_path": os.path.abspath(csv_path),
    }

    joblib.dump(artifact, filepath)

    return {
        "model_file": os.path.basename(filepath),
        "artifact": artifact,
    }


def load_fraud_model(filepath: str) -> Dict:
    model_data = joblib.load(filepath)
    if not isinstance(model_data, dict) or "pipeline" not in model_data:
        raise ValueError("Invalid fraud model artifact format")
    return model_data


def predict_fraud(
    model_data: Dict,
    records: Optional[List[Dict]] = None,
    input_data: Optional[List[List[float]]] = None,
) -> Dict:
    pipeline = model_data["pipeline"]
    feature_order = model_data.get("feature_order", [])
    threshold = float(model_data.get("metrics", {}).get("threshold", 0.5))

    if records is not None:
        X_input = pd.DataFrame(records)
        if feature_order:
            missing = [c for c in feature_order if c not in X_input.columns]
            if missing:
                raise ValueError(f"Missing features in records: {missing}")
            X_input = X_input[feature_order]
    elif input_data is not None:
        if not feature_order:
            raise ValueError("Model artifact has no feature_order to map input_data")
        X_input = pd.DataFrame(input_data, columns=feature_order)
    else:
        raise ValueError("Either 'records' or 'input_data' is required")

    probabilities = pipeline.predict_proba(X_input)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    contributors = _top_risk_contributors(pipeline, X_input, feature_order, top_n=5)

    return {
        "predictions": predictions.tolist(),
        "probabilities": probabilities.round(6).tolist(),
        "threshold": threshold,
        "top_risk_contributors": contributors,
    }

