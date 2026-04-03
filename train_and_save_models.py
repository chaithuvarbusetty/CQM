"""
train_and_save_models.py
Train and save a fraud-detection model from a CSV dataset.

Usage examples:
  python train_and_save_models.py --csv data/creditcard.csv --algorithm random_forest
  python train_and_save_models.py --generate-demo-data
"""

import argparse
import os

import pandas as pd
from sklearn.datasets import make_classification

from utils.fraud_pipeline import FRAUD_ALGORITHMS, train_fraud_model_from_csv


def _generate_demo_dataset(output_csv: str, n_samples: int = 12000) -> str:
    """Create an imbalanced synthetic dataset to test the training pipeline quickly."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=30,
        n_informative=10,
        n_redundant=6,
        n_classes=2,
        weights=[0.995, 0.005],
        class_sep=1.2,
        random_state=42,
    )

    cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
    df = pd.DataFrame(X, columns=cols)
    df["Class"] = y
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a realistic fraud detection model and persist artifact")
    parser.add_argument("--csv", dest="csv_path", default=None, help="Path to fraud CSV (must contain target column)")
    parser.add_argument("--target", dest="target_column", default="Class", help="Target column name")
    parser.add_argument("--algorithm", default="random_forest", choices=list(FRAUD_ALGORITHMS.keys()))
    parser.add_argument("--filename", default=None, help="Output model file name without extension")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of folds for model comparison CV")
    parser.add_argument("--no-comparison", action="store_true", help="Disable automatic algorithm comparison report")
    parser.add_argument("--auto-select-best", action="store_true", help="Pick best algorithm from CV report")
    parser.add_argument(
        "--generate-demo-data",
        action="store_true",
        help="Generate a local demo dataset if you do not have real CSV yet",
    )
    parser.add_argument("--demo-path", default="data/fraud_demo.csv", help="Path for generated demo CSV")

    args = parser.parse_args()

    csv_path = args.csv_path
    if args.generate_demo_data:
        csv_path = _generate_demo_dataset(args.demo_path)
        print(f"Generated demo dataset at: {csv_path}")

    if not csv_path:
        raise SystemExit("Please provide --csv or use --generate-demo-data")

    result = train_fraud_model_from_csv(
        csv_path=csv_path,
        algorithm=args.algorithm,
        target_column=args.target_column,
        cv_folds=args.cv_folds,
        run_comparison=not args.no_comparison,
        auto_select_best=args.auto_select_best,
        filename=args.filename,
    )

    artifact = result["artifact"]
    print("=" * 64)
    print("Fraud model training finished")
    print("=" * 64)
    print(f"Model file: {result['model_file']}")
    print(f"Algorithm: {artifact['algorithm']}")
    print(f"Train/Val/Test: {artifact['n_train_samples']}/{artifact['n_validation_samples']}/{artifact['n_test_samples']}")
    print(f"Threshold: {artifact['metrics']['threshold']}")
    print(f"ROC-AUC: {artifact['metrics']['roc_auc']}")
    print(f"PR-AUC: {artifact['metrics']['pr_auc']}")
    print(f"Recall: {artifact['metrics']['recall']}")
    print(f"Precision: {artifact['metrics']['precision']}")
    print(f"F1-score: {artifact['metrics']['f1_score']}")
    comparison = artifact.get("comparison_report")
    if comparison:
        print(f"Best-by-{comparison['metric']}: {comparison.get('best_model_name')} ({comparison.get('best_algorithm')})")


if __name__ == "__main__":
    main()
