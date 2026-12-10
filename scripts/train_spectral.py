
"""Train and benchmark spectral classification models."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from src.config import (
    load_config,
    resolve_path,
    create_output_directories
)

from src.spectral_classifier import (
    SpectralClassifierBenchmark
)

from src.evaluation import (
    evaluate_classifier,
    get_classification_report,
    get_confusion_matrix,
    print_metrics
)


def main():

    parser = argparse.ArgumentParser(
        description="Train spectral baseline classifiers."
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None
    )

    args = parser.parse_args()

    config = load_config(args.config)

    create_output_directories(config)

    results_dir = resolve_path(
        config["paths"]["results"]
    )

    models_dir = resolve_path(
        config["paths"]["models"]
    )

    features_path = (
        results_dir / "spectral_features_split.csv"
    )

    if not features_path.is_file():

        raise FileNotFoundError(
            "Run python -m scripts.prepare_splits first."
        )

    df = pd.read_csv(features_path)

    num_bands = config["dataset"][
        "num_spectral_bands"
    ]

    feature_columns = [
        f"band_{i}"
        for i in range(num_bands)
    ]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    # Verify that sequences do not overlap.
    train_groups = set(train_df["sequence_id"])
    val_groups = set(val_df["sequence_id"])
    test_groups = set(test_df["sequence_id"])

    if (
        train_groups & val_groups
        or train_groups & test_groups
        or val_groups & test_groups
    ):

        raise ValueError("Sequence leakage detected.")

    X_train = train_df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    X_val = val_df[
        feature_columns
    ].to_numpy(dtype=np.float64)

    y_train = train_df[
        "class_id"
    ].to_numpy(dtype=int)

    y_val = val_df[
        "class_id"
    ].to_numpy(dtype=int)

    class_ids = sorted(np.unique(y_train).tolist())

    class_mapping = (
        train_df[["class_id", "class_name"]]
        .drop_duplicates()
        .set_index("class_id")["class_name"]
        .to_dict()
    )

    class_names = [
        class_mapping[cid]
        for cid in class_ids
    ]

    if not np.isfinite(X_train).all():
        raise ValueError("Invalid training features.")

    if not np.isfinite(X_val).all():
        raise ValueError("Invalid validation features.")

    print("\n" + "=" * 60)
    print("SPECTRALRECYCLE AI - CLASSIFIER BENCHMARK")
    print("=" * 60)

    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))
    print("Reserved test samples:", len(test_df))
    print("Spectral bands:", num_bands)
    print("Classes:", class_names)

    benchmark = SpectralClassifierBenchmark(config)

    results = benchmark.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        class_ids
    )

    comparison_path = (
        results_dir / "baseline_model_comparison.csv"
    )

    results.to_csv(
        comparison_path,
        index=False
    )

    best_summary = benchmark.get_best_model_summary()

    best_summary.to_csv(
        results_dir / "best_baseline_models.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("BEST MODEL CONFIGURATIONS")
    print("=" * 60)

    print(best_summary.to_string(index=False))

    print("\nBest overall model:")
    print(benchmark.best_model_name)

    best_model = benchmark.best_model

    predictions = best_model.predict(X_val)

    metrics = evaluate_classifier(
        y_val,
        predictions,
        class_ids
    )

    print("\nBest model validation performance:")

    print_metrics(metrics)

    report = get_classification_report(
        y_val,
        predictions,
        class_ids,
        class_names
    )

    pd.DataFrame(report).transpose().to_csv(
        results_dir / "baseline_validation_report.csv"
    )

    cm = get_confusion_matrix(
        y_val,
        predictions,
        class_ids
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        results_dir / "baseline_validation_confusion.csv"
    )

    # Save the best configuration of each model family.
    for name, model in benchmark.best_models.items():

        filename = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        joblib.dump(
            model,
            models_dir / f"baseline_{filename}.joblib"
        )

    joblib.dump(
        best_model,
        models_dir / "best_spectral_baseline.joblib"
    )

    metadata = {
        "model": benchmark.best_model_name,

        "parameters": benchmark.best_parameters[
            benchmark.best_model_name
        ],

        "num_bands": num_bands,
        "feature_columns": feature_columns,
        "class_ids": class_ids,
        "class_names": class_names,

        "training_samples": len(train_df),
        "validation_samples": len(val_df),
        "reserved_test_samples": len(test_df),

        "validation_metrics": metrics,
        "test_evaluated": False
    }

    with (
        results_dir / "baseline_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(metadata, file, indent=4)

    print("\nSaved model comparison:", comparison_path)

    print("\nClassifier benchmarking completed!")

    print("Test set remains reserved for final evaluation.")


if __name__ == "__main__":
    main()
